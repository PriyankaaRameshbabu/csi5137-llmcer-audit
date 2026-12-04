import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / 'upstream-llmcer'
sys.path.insert(0, str(UP))


def validate_partition(part, universe):
    flat = [r for c in part for r in c]
    if any(not c for c in part):
        raise ValueError('Empty cluster')
    if len(flat) != len(set(flat)) or set(flat) != set(universe):
        raise ValueError('Missing, duplicate or unexpected record IDs')


def load_partition(path):
    return [list(map(int, line.split())) for line in
            Path(path).read_text().splitlines() if line.strip()]


def read_gt(path, universe):
    parent = {r: r for r in universe}
    covered = set()

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    with open(path, newline='', encoding='utf-8-sig') as f:
        for i, row in enumerate(csv.reader(f)):
            if not row or not any(x.strip() for x in row):
                continue
            try:
                a, b = map(int, row[:2])
            except ValueError:
                if i == 0 and len(row) >= 2 and all(not x.strip().isdigit() for x in row[:2]):
                    continue
                raise ValueError(f'Malformed GT row {i + 1}: {row}')
            if a not in parent or b not in parent:
                raise ValueError(f'Unknown GT IDs: {a}, {b}')
            covered.update((a, b))
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    if not covered:
        raise ValueError('No GT edges parsed')
    groups = {}
    for r in sorted(universe):
        groups.setdefault(find(r), []).append(r)
    return list(groups.values()), covered


def restrict(part, ids):
    return [[r for r in c if r in ids] for c in part if any(r in ids for r in c)]


def metrics(pred, gold):
    universe = {r for c in gold for r in c}
    validate_partition(gold, universe)
    validate_partition(pred, universe)
    p = {r: i for i, c in enumerate(pred) for r in c}
    g = {r: j for j, c in enumerate(gold) for r in c}
    m = np.zeros((len(pred), len(gold)), dtype=np.int64)
    for r in universe:
        m[p[r], g[r]] += 1
    n = len(universe)
    if not n:
        raise ValueError('Empty evaluation universe')
    rows, cols = linear_sum_assignment(-m)
    acc = float(m[rows, cols].sum() / n)
    purity = float(m.max(axis=1).sum() / n)
    inverse = float(m.max(axis=0).sum() / n)

    def harmonic(a, b):
        return 2 * a * b / (a + b) if a + b else 0.0

    def choose2(x):
        return x * (x - 1) // 2

    tp = int(choose2(m).sum())
    pred_pos = int(choose2(m.sum(axis=1)).sum())
    gold_pos = int(choose2(m.sum(axis=0)).sum())
    pp = tp / pred_pos if pred_pos else 0.0
    pr = tp / gold_pos if gold_pos else 0.0
    bc_p = float(((m.astype(float) ** 2) / m.sum(axis=1)[:, None]).sum() / n)
    bc_r = float(((m.astype(float) ** 2) / m.sum(axis=0)[None, :]).sum() / n)
    assert acc <= min(purity, inverse) + 1e-12
    return dict(n=n, acc=acc, purity=purity, inverse_purity=inverse,
                fp_measure=harmonic(purity, inverse), pairwise_precision=pp,
                pairwise_recall=pr, pairwise_f1=harmonic(pp, pr),
                false_merge_pairs=pred_pos-tp, false_split_pairs=gold_pos-tp,
                true_positive_pairs=tp, bcubed_precision=bc_p,
                bcubed_recall=bc_r, bcubed_f1=harmonic(bc_p, bc_r),
                clusters=len(pred))


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def apply_move(current, source, target_anchor):
    src = next(c for c in current if source in c)
    dst = next(c for c in current if target_anchor in c)
    if src == dst or src != [source]:
        raise ValueError('Source is no longer an independent singleton')
    dst.append(source)
    current.remove(src)


def proposals(baseline, sim):
    targets = [(i, sorted(c)) for i, c in enumerate(baseline) if len(c) >= 2]
    if len(targets) < 2:
        raise ValueError('Need at least two non-singleton target clusters')
    out = []
    for c in baseline:
        if len(c) != 1:
            continue
        r = c[0]
        ranked = sorted(targets, key=lambda t: (-max(float(sim[r, x]) for x in t[1]), t[0]))
        options = []
        for i, members in ranked[:2]:
            nearest = min(members, key=lambda x: (-float(sim[r, x]), x))
            medoid = min(members, key=lambda x: (-float(np.mean(sim[x, members])), x))
            if medoid == nearest:
                medoid = min((x for x in members if x != nearest),
                             key=lambda x: (float(sim[nearest, x]), x))
            options.append(dict(target=i, reps=[nearest, medoid],
                                score=float(sim[r, nearest])))
        out.append(dict(record=r, score=options[0]['score'], options=options))
    return sorted(out, key=lambda x: (-x['score'], x['record']))


def checked_similarity(data_path, df, id_col, out):
    from llmcer.vectorization import cal_total_simi_vector
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', RuntimeWarning)
        vectors, sim, vector_df = cal_total_simi_vector(data_path)
    v = np.asarray(vectors, dtype=np.float64)
    sim = np.asarray(sim)
    if v.ndim != 2 or v.shape[0] != len(df):
        raise ValueError('Unexpected embedding shape')
    finite_rows = np.isfinite(v).all(axis=1)
    norms = np.linalg.norm(v, axis=1)
    bad_norms = ~np.isfinite(norms) | (norms <= 1e-12)
    valid_shape = sim.shape == (len(df), len(df))
    finite = bool(np.isfinite(sim).all())
    diagnostics = dict(vector_shape=list(v.shape), similarity_shape=list(sim.shape),
        invalid_vector_ids=np.flatnonzero(~finite_rows).tolist(),
        zero_or_invalid_norm_ids=np.flatnonzero(bad_norms).tolist(),
        nonfinite_similarity_count=int((~np.isfinite(sim)).sum()),
        warnings=[str(w.message) for w in caught])
    if valid_shape and finite:
        diagnostics.update(sim_min=float(sim.min()), sim_max=float(sim.max()),
            max_asymmetry=float(np.max(np.abs(sim-sim.T))),
            max_diagonal_error=float(np.max(np.abs(np.diag(sim)-1))))
    save_json(out/'similarity_diagnostics.json', diagnostics)
    if not finite_rows.all() or bad_norms.any():
        raise ValueError('Invalid/zero-norm embeddings: inspect logged IDs')
    if not valid_shape or not finite:
        raise ValueError('Invalid similarity: investigate before any LLM requests')
    if (diagnostics['max_asymmetry'] > 1e-5 or
        diagnostics['max_diagonal_error'] > 1e-5 or
        sim.min() < -1.00001 or sim.max() > 1.00001):
        raise ValueError('Unexpected cosine similarity invariants')
    if [int(x) for x in vector_df[id_col]] != list(range(len(df))):
        raise ValueError('Vectorization changed record ordering')
    return sim, vector_df


def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    return sum((a > b) + 0.5*(a == b) for a in pos for b in neg)/(len(pos)*len(neg))


def retrieval_diagnostics(base, candidates, gold, covered, budget=20):
    gt = {r:i for i,c in enumerate(gold) for r in c}
    gt_sizes = Counter(gt.values())
    targets = [c for c in base if len(c) >= 2]
    rows = []
    for item in candidates:
        r = item['record']
        same = lambda x: gt[x] == gt[r]
        any_mate = gt_sizes[gt[r]] > 1
        eligible = any(same(x) for c in targets for x in c)
        top2 = any(same(x) for o in item['options'] for x in base[o['target']])
        reps = any(same(x) for o in item['options'] for x in o['reps'])
        all_reps = [o for o in item['options'] if all(same(x) for x in o['reps'])]
        pure = [o for o in all_reps if all(same(x) for x in base[o['target']])]
        safe = pure[0]['target'] if len(all_reps) == 1 and len(pure) == 1 else None
        rows.append(dict(record=r, score=item['score'], gt_covered=r in covered,
            any_true_mate=any_mate, eligible_true_mate=eligible, top2_hit=top2,
            representative_hit=reps, all_reps_match=bool(all_reps),
            pure_target_hit=bool(pure), safe_target=safe))
    counts = {k:sum(bool(row[k]) for row in rows) for k in
              ('any_true_mate','eligible_true_mate','top2_hit','representative_hit',
               'all_reps_match','pure_target_hit')}
    counts['safe_unique_target'] = sum(row['safe_target'] is not None for row in rows)

    def ratio(a,b):
        return a/b if b else None
    scores = [row['score'] for row in rows]
    baseline = metrics(base, gold)

    def oracle(order):
        current = [c.copy() for c in base]
        applied = 0
        for row in order:
            target = row['safe_target']
            if target is not None:
                apply_move(current, row['record'], base[target][0])
                applied += 1
        m = metrics(current, gold)
        return dict(applied=applied, metrics=m,
            delta_acc=m['acc']-baseline['acc'],
            delta_fp=m['fp_measure']-baseline['fp_measure'],
            delta_pairwise_f1=m['pairwise_f1']-baseline['pairwise_f1'])

    random_oracles = []
    for seed in (0,1,2):
        order = rows.copy()
        random.Random(seed).shuffle(order)
        random_oracles.append(dict(seed=seed, **oracle(order[:budget])))
    return dict(source_count=len(rows), counts=counts,
        source_gt_covered=sum(row['gt_covered'] for row in rows),
        eligible_fraction_of_true_mate=ratio(counts['eligible_true_mate'], counts['any_true_mate']),
        top2_recall_among_eligible=ratio(counts['top2_hit'], counts['eligible_true_mate']),
        representative_recall_among_eligible=ratio(counts['representative_hit'], counts['eligible_true_mate']),
        representative_recall_among_all_true_mate=ratio(counts['representative_hit'], counts['any_true_mate']),
        representative_recall_given_top2=ratio(counts['representative_hit'], counts['top2_hit']),
        auc_any_true_mate=auc(scores,[row['any_true_mate'] for row in rows]),
        auc_eligible_true_mate=auc(scores,[row['eligible_true_mate'] for row in rows]),
        auc_safe_unique_target=auc(scores,[row['safe_target'] is not None for row in rows]),
        safe_oracle_all=oracle(rows),
        safe_oracle_maxlink_budget=oracle(rows[:budget]),
        safe_oracle_random_budget=random_oracles, budget=budget, rows=rows)


def prompt_for(item, df, format_records):
    r = item['record']
    a, b = item['options']
    return (
        'Determine whether the query citation refers to the same publication as '
        'ALL representatives of exactly one candidate group. Compare title, authors, '
        'venue and year where available; missing fields are not automatic contradictions. '
        'If evidence is insufficient, contradictory, or both groups look plausible, '
        'choose KEEP. Do not merge the candidate groups. Return only JSON: '
        '{"decision":"A"}, {"decision":"B"}, or {"decision":"KEEP"}.\n'
        'QUERY:\n' + format_records([r], df) + '\nGROUP A:\n' +
        format_records(a['reps'], df) + '\nGROUP B:\n' + format_records(b['reps'], df)
    )


def verify_one(client, model, prompt):
    response = client.chat.completions.create(
        model=model, messages=[{'role': 'system', 'content':
            'You are a conservative bibliographic entity resolution verifier.'},
            {'role': 'user', 'content': prompt}], temperature=0,
        max_tokens=1024, response_format={'type': 'json_object'},
        extra_body={'options': {'num_ctx': 8192}})
    raw = response.choices[0].message.content
    usage = getattr(response, 'usage', None)
    try:
        parsed = json.loads(raw)
        decision = parsed['decision']
        if set(parsed) != {'decision'} or decision not in ('A', 'B', 'KEEP'):
            raise ValueError('Unexpected response')
        if response.choices[0].finish_reason != 'stop':
            raise ValueError('Truncated response')
        invalid = False
    except (TypeError, ValueError, KeyError):
        decision, invalid = 'KEEP', True
    return decision, invalid, raw, {
        'input_tokens': getattr(usage, 'prompt_tokens', 0) or 0,
        'output_tokens': getattr(usage, 'completion_tokens', 0) or 0,
        'usage_reported': usage is not None}


def run_repair(args, base, df, sim, gold, out):
    from openai import OpenAI
    from llmcer.data_utils import get_prompt_from_indices
    model = os.environ.get('OPENAI_MODEL', 'llama3.1-8k')
    if model != 'llama3.1-8k':
        raise ValueError('Use the same local baseline model')
    client = OpenAI(base_url='http://localhost:11434/v1', api_key='ollama',
                    max_retries=0, timeout=240)
    candidates = proposals(base, sim)
    if args.ranking == 'random':
        random.Random(args.random_seed).shuffle(candidates)
    if len(candidates) < args.budget:
        raise ValueError('Not enough candidates for a matched budget')
    save_json(out / 'candidate_schedule.json', candidates)
    current = [c.copy() for c in base]
    universe = {r for c in gold for r in c}
    attempted = 0
    decisions = Counter()
    helpful = harmful = unchanged = invalid_count = 0
    input_tokens = output_tokens = 0
    started = time.monotonic()
    baseline_metrics = metrics(base, gold)
    with (out / 'events.jsonl').open('w') as log:
        for item in candidates[:args.budget]:
            r = item['record']
            prompt = prompt_for(item, df, get_prompt_from_indices)
            attempted += 1
            log.write(json.dumps({'event': 'request', 'request': attempted,
                                   'record': r, 'options': item['options'],
                                   'prompt': prompt}) + '\n')
            log.flush()
            try:
                decision, invalid, raw, usage = verify_one(client, model, prompt)
            except Exception as e:
                log.write(json.dumps({'event': 'error', 'request': attempted,
                                       'error': str(e)}) + '\n')
                log.flush()
                save_json(out / 'status.json', {'status': 'incomplete',
                                                'actual_requests': attempted})
                raise
            decisions[decision] += 1
            invalid_count += int(invalid)
            input_tokens += usage['input_tokens']
            output_tokens += usage['output_tokens']
            before = metrics(current, gold)
            if decision in ('A', 'B'):
                option = item['options'][0 if decision == 'A' else 1]
                apply_move(current, r, option['reps'][0])
            validate_partition(current, universe)
            after = metrics(current, gold)
            delta = after['pairwise_f1'] - before['pairwise_f1']
            if decision in ('A', 'B'):
                helpful += int(delta > 1e-12)
                harmful += int(delta < -1e-12)
                unchanged += int(abs(delta) <= 1e-12)
            log.write(json.dumps({'event': 'response', 'request': attempted,
                 'record': r, 'decision': decision, 'invalid': invalid,
                 'raw': raw, **usage, 'delta_pairwise_f1': delta,
                 'delta_false_merge_pairs': after['false_merge_pairs']-before['false_merge_pairs'],
                 'delta_false_split_pairs': after['false_split_pairs']-before['false_split_pairs'],
                 'delta_acc': after['acc']-before['acc']}) + '\n')
            log.flush()
            (out / 'checkpoint.txt').write_text('\n'.join(' '.join(map(str,c)) for c in current)+'\n')
    final = metrics(current, gold)
    save_json(out / 'metrics.json', {'baseline': baseline_metrics, 'repair': final,
               'delta_acc': final['acc']-baseline_metrics['acc'],
               'delta_fp': final['fp_measure']-baseline_metrics['fp_measure'],
               'delta_pairwise_f1': final['pairwise_f1']-baseline_metrics['pairwise_f1'],
               'actual_requests': attempted,
               'moves': decisions['A']+decisions['B'],
               'abstentions': decisions['KEEP'],
               'valid_abstentions': decisions['KEEP']-invalid_count,
               'invalid_outputs': invalid_count,
               'abstention_rate': decisions['KEEP']/attempted,
               'helpful_moves_pairwise_f1': helpful,
               'harmful_moves_pairwise_f1': harmful,
               'unchanged_moves_pairwise_f1': unchanged,
               'input_tokens_reported': input_tokens, 'output_tokens_reported': output_tokens,
               'wall_time_seconds': time.monotonic()-started,
               'delta_false_merge_pairs': final['false_merge_pairs']-baseline_metrics['false_merge_pairs'],
               'delta_false_split_pairs': final['false_split_pairs']-baseline_metrics['false_split_pairs']})
    (out / 'clusters.txt').write_text('\n'.join(' '.join(map(str,c)) for c in current)+'\n')
    save_json(out / 'status.json', {'status': 'complete', 'actual_requests': attempted})


def main():
    from llmcer.id_utils import get_id_column
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['validate', 'retrieve', 'repair'], required=True)
    ap.add_argument('--partition', default=str(ROOT/'results/B0_cora_seed0.txt'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--ranking', choices=['maxlink', 'random'], default='maxlink')
    ap.add_argument('--random-seed', type=int, default=0)
    ap.add_argument('--budget', type=int, choices=[2, 5, 10, 20], default=10)
    args = ap.parse_args()
    data_path = os.environ.get('DATASET_PATH', str(UP/'datasets/cora/cora.csv'))
    gt_path = os.environ.get('GROUND_TRUTH_PATH', str(UP/'datasets/cora/gt.csv'))
    try:
        df = pd.read_csv(data_path, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(data_path, encoding='MacRoman')
    id_col = get_id_column(df)
    if id_col is None or [int(x) for x in df[id_col]] != list(range(len(df))):
        raise ValueError('Cora row/ID identity not verified')
    universe = set(range(len(df)))
    if len(universe) != 1295:
        raise ValueError('Expected full Cora dataset')
    base = load_partition(args.partition)
    validate_partition(base, universe)
    gold, covered = read_gt(gt_path, universe)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    save_json(out/'manifest.json', {**vars(args), 'dataset_sha256': digest(data_path),
               'gt_sha256': digest(gt_path), 'partition_sha256': digest(args.partition),
               'model': os.environ.get('OPENAI_MODEL', 'llama3.1-8k')})
    if args.mode == 'validate':
        result = {'all_records_missing_gt_as_singletons': metrics(base, gold),
                  'gt_covered_records_only': metrics(restrict(base, covered),
                                                     restrict(gold, covered)),
                  'missing_gt_ids': sorted(universe-covered), 'gt_groups': len(gold)}
        save_json(out/'metric_validation.json', result)
        print(json.dumps(result, indent=2))
        return
    sim, vector_df = checked_similarity(data_path, df, id_col, out)
    if args.mode == 'retrieve':
        result = retrieval_diagnostics(base, proposals(base, sim), gold, covered, args.budget)
        save_json(out/'retrieval.json', result)
        print(json.dumps({k:v for k,v in result.items() if k != 'rows'}, indent=2))
        return
    run_repair(args, base, vector_df, sim, gold, out)


if __name__ == '__main__':
    main()

"""Score HiSpace predictions.

Each question scores 100 * (c - 1/K) / (1 - 1/K), with c = 1 for the right letter and K the number of options, so
guessing scores 0 and a perfect answer 100. A task's score is the mean over its questions, and the overall score (Avg)
is the unweighted mean over the 16 tasks. As in the paper's tables, every score is rounded to two decimals, the task
scores before Avg is taken. A question without a prediction, or with a prediction of null, counts as wrong.
--bootstrap N adds 95% intervals of Avg from N resamples of the questions within each task.

usage:
  python eval/score.py --questions hispace/questions.jsonl preds/*.jsonl [--accuracy] [--by family] [--bootstrap 2000]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_predictions(path, rerun=None):
    """id -> predicted letter (or None); rows of `rerun` replace those of the same id."""
    preds = {}
    for p in [path] + ([rerun] if rerun else []):
        for line in Path(p).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                preds[row['id']] = row.get('prediction')
    return preds


def mean(values):
    return round(100 * sum(values) / len(values), 2)


def scores(questions, preds, group='type'):
    """(per-group normalized score, per-group accuracy, Avg over the 16 tasks, overall accuracy)."""
    norm, acc, by_type = defaultdict(list), defaultdict(list), defaultdict(list)
    for q in questions:
        k = len(q['options'])
        c = float(preds.get(q['id']) == q['answer'])
        s = (c - 1 / k) / (1 - 1 / k)
        norm[q[group]].append(s)
        acc[q[group]].append(c)
        by_type[q['type']].append(s)
    tasks = [mean(v) for v in by_type.values()]
    avg = round(sum(tasks) / len(tasks), 2)
    overall = mean([float(preds.get(q['id']) == q['answer']) for q in questions])
    return {g: mean(v) for g, v in norm.items()}, {g: mean(v) for g, v in acc.items()}, avg, overall


def bootstrap(questions, preds, reps, seed=0):
    """95% percentile interval of Avg, resampling the questions within each task."""
    import numpy as np
    by_type = defaultdict(list)
    for q in questions:
        k = len(q['options'])
        by_type[q['type']].append(100 * (float(preds.get(q['id']) == q['answer']) - 1 / k) / (1 - 1 / k))
    rng = np.random.default_rng(seed)
    means = []
    for t in sorted(by_type):
        v = np.array(by_type[t])
        means.append(v[rng.integers(0, len(v), (reps, len(v)))].mean(1))
    lo, hi = np.percentile(np.mean(means, 0), [2.5, 97.5])
    return float(lo), float(hi)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('predictions', nargs='+', help='predictions JSONL files, one per model (named by file stem)')
    p.add_argument('--questions', required=True, help='questions.jsonl of the release')
    p.add_argument('--rerun', help='predictions that replace those of the same ids (one prediction file only)')
    p.add_argument('--by', default='type', choices=('type', 'family', 'form', 'time_class', 'reference_frame',
                                                     'camera', 'dataset'), help='columns of the table (default type)')
    p.add_argument('--accuracy', action='store_true', help='raw accuracy (%%) in place of normalized scores')
    p.add_argument('--bootstrap', type=int, default=0, metavar='N', help='95%% interval of Avg from N resamples')
    p.add_argument('--json', help='also write every score to this JSON file')
    p.add_argument('--markdown', action='store_true', help='print a Markdown table (Avg and the columns)')
    args = p.parse_args()
    if args.rerun and len(args.predictions) > 1:
        raise SystemExit('--rerun goes with one prediction file')
    questions = [json.loads(line) for line in Path(args.questions).read_text().splitlines()]
    groups = sorted({str(q[args.by]) for q in questions})
    for q in questions:
        q[args.by] = str(q[args.by])
    report = {}
    for f in args.predictions:
        preds = load_predictions(f, args.rerun)
        norm, acc, avg, overall = scores(questions, preds, args.by)
        report[Path(f).stem] = r = {'avg': avg, 'accuracy': overall, 'normalized': norm, 'raw_accuracy': acc,
                                    'answered': sum(preds.get(q['id']) is not None for q in questions)}
        if args.bootstrap:
            r['avg_ci95'] = bootstrap(questions, preds, args.bootstrap)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1) + '\n')
    if args.markdown:
        print('| Model | Avg |' + ''.join(f' {g} |' for g in groups))
        print('|---|---:|' + '---:|' * len(groups))
        for m, r in report.items():
            cells = r['raw_accuracy'] if args.accuracy else r['normalized']
            print(f'| {m} | {r["avg"]:.1f} |' + ''.join(f' {cells[g]:.1f} |' for g in groups))
        return
    width = max(len(m) for m in report)
    head = f'{"model":{width}}  {"Avg":>6}' + (f'  {"95% CI":>13}' if args.bootstrap else '') + f'  {"Acc":>6}'
    print(head + ''.join(f'  {g[:6]:>6}' for g in groups))
    for m, r in report.items():
        cells = r['raw_accuracy'] if args.accuracy else r['normalized']
        line = f'{m:{width}}  {r["avg"]:6.1f}'
        if args.bootstrap:
            line += f'  [{r["avg_ci95"][0]:5.1f}, {r["avg_ci95"][1]:5.1f}]'
        print(line + f'  {r["accuracy"]:6.1f}' + ''.join(f'  {cells.get(g, float("nan")):6.1f}' for g in groups))
    print(f'{len(questions)} questions; Avg: mean chance-normalized score over the {len({q["type"] for q in questions})} '
          f'tasks; Acc: raw accuracy over all questions; columns: {"accuracy" if args.accuracy else "normalized"} by {args.by}')


if __name__ == '__main__':
    main()

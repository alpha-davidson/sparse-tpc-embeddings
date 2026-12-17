"""Score hit count and total recorded charge without using an encoder."""

import argparse
import csv
from pathlib import Path

import numpy as np

from sparse_tpc.datasets import TASKS, kfold_split, load_folder
from sparse_tpc.probes import probe


EVAL_TASKS = ("Mg20-3", "Mg21-3", "O16-3", "B10-2")
N_FOLDS = 5
SPLIT_SEED = 28


def event_features(points):
    """Return the number of hits and the sum of the recorded hit charges."""
    return len(points), points[:, 3].sum(dtype=np.float64)


def evaluate_task(events, task):
    features = np.asarray([event_features(e.points) for e in events])
    labels = np.asarray([task.label(e.raw_label) for e in events])
    index = {event.event_id: i for i, event in enumerate(events)}
    rows = []
    for fold in range(N_FOLDS):
        train, val, test = kfold_split(events, fold, k=N_FOLDS, seed=SPLIT_SEED)
        train_idx = [index[e.event_id] for e in train + val]
        test_idx = [index[e.event_id] for e in test]
        scores = probe(features[train_idx], labels[train_idx],
                       features[test_idx], labels[test_idx])
        for classifier, metrics in scores.items():
            rows.append(dict(task=task.name, fold=fold, split_seed=SPLIT_SEED,
                             classifier=classifier, train_events=len(train_idx),
                             test_events=len(test_idx), **metrics))
    return rows


def summarize(rows):
    groups = {}
    for row in rows:
        key = row["task"], row["classifier"]
        groups.setdefault(key, []).append(row)

    summary = []
    for (task, classifier), folds in groups.items():
        accuracy = [row["accuracy"] for row in folds]
        f1 = [row["macro_f1"] for row in folds]
        # Use population SD, as in scripts/make_tables.py.
        summary.append(dict(task=task, classifier=classifier,
                            folds=len(folds), accuracy_mean=np.mean(accuracy),
                            accuracy_std=np.std(accuracy), macro_f1_mean=np.mean(f1),
                            macro_f1_std=np.std(f1)))
    return summary


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="folder containing the datasets")
    parser.add_argument("--out", type=Path, required=True, help="output folder for the CSVs")
    args = parser.parse_args()

    rows = []
    for name in EVAL_TASKS:
        task = TASKS[name]
        print(f"Evaluating {name}", flush=True)
        rows.extend(evaluate_task(load_folder(args.data_root, task.folder), task))

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "per_fold_results.csv", rows)
    write_csv(args.out / "summary_results.csv", summarize(rows))
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()

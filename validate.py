import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from evaluation import metrics
from main import default_data_dir
from model import THRESHOLDS, decide, fit, scores
from prices import NONE, clean_train, read

FIRST = "TF-IDF + LR + CatBoost"
ENSEMBLE = "Ensemble"
GRID = [i / 100 for i in range(20, 66, 5)]


def folds(chats, n=4):
    strata = [f"{c.vertical}/{c.target != NONE}" for c in chats]
    groups = [c.id for c in chats]
    splitter = StratifiedGroupKFold(n, shuffle=True, random_state=42)
    for tr, held in splitter.split(chats, strata, groups):
        yield [chats[i] for i in tr], [chats[i] for i in held]


def calibrate(chats, decisions):
    thresholds = {}
    for v in THRESHOLDS:
        rows = [(c.target, d.span, d.score) for c, d in zip(chats, decisions, strict=True)
                if c.vertical == v]
        if not rows:
            continue
        gold, best, scores = map(np.asarray, zip(*rows))
        correct = (gold != NONE) & (best == gold)
        positives = (gold != NONE).sum()

        def f1(t):
            detected = scores >= t
            total = positives + detected.sum()
            return 2 * (correct & detected).sum() / total if total else 0

        thresholds[v] = max(GRID, key=f1)
    return thresholds


def show(name, chats, decisions):
    result = metrics(chats, [d.answer for d in decisions])
    fields = [f"{key}={result[key]:.2%}" for key in ("macro", *THRESHOLDS)
              if result.get(key) is not None]
    print(name, *fields)


def changes(name, chats, before, after):
    gold = np.array([c.target for c in chats])
    old = gold == [d.answer for d in before]
    new = gold == [d.answer for d in after]
    print(f"{name} | fixed={(~old & new).sum()} lost={(old & ~new).sum()}")


def score_split(train, held, experiment=False):
    first = scores(fit(train), held)
    results = {FIRST: first}
    if experiment:
        from ensemble import ensemble_scores
        results[ENSEMBLE] = ensemble_scores(train, held, first)
    return results


def tune(chats, results):
    return {name: calibrate(chats, decide(chats, values)) for name, values in results.items()}


def evaluate(chats, results, thresholds):
    decisions = {}
    for name, values in results.items():
        decisions[name] = decide(chats, values, thresholds=thresholds[name])
        show(name, chats, decisions[name])
    if ENSEMBLE in decisions:
        changes("Ensemble vs first", chats, decisions[FIRST], decisions[ENSEMBLE])
    return decisions


def pooled_oof(train, n=4, experiment=False):
    chats, parts = [], {}
    for i, (tr, held) in enumerate(folds(train, n), 1):
        print(f"Fold {i}/{n} | train {len(tr)} | held out {len(held)}", flush=True)
        for name, values in score_split(tr, held, experiment).items():
            parts.setdefault(name, []).append(values)
        chats.extend(held)
    results = {name: np.concatenate(arrays) for name, arrays in parts.items()}
    thresholds = tune(chats, results)
    print("Selected on pooled OOF", thresholds)
    evaluate(chats, results, thresholds)
    return thresholds


def nested(train):
    chats, first, mixed = [], [], []
    for i, (tr, held) in enumerate(folds(train), 1):
        learn, tune_set = next(folds(tr))
        thresholds = tune(tune_set, score_split(learn, tune_set, experiment=True))
        print(f"Fold {i} | {thresholds}", flush=True)
        decisions = evaluate(held, score_split(tr, held, experiment=True), thresholds)
        chats.extend(held)
        first.extend(decisions[FIRST])
        mixed.extend(decisions[ENSEMBLE])
    show("Pooled first", chats, first)
    show("Pooled ensemble", chats, mixed)
    changes("Pooled ensemble vs first", chats, first, mixed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--mode", choices=("oof", "val", "compare", "nested"), default="oof")
    parser.add_argument("--folds", type=int, choices=(2, 4), default=4, help="Folds for oof or compare")
    args = parser.parse_args()
    train = clean_train(read("train", args.data_dir))
    if args.mode == "nested":
        return nested(train)
    if args.mode == "oof":
        return pooled_oof(train, args.folds)

    experiment = args.mode == "compare"
    thresholds = pooled_oof(train, args.folds, experiment=True) if experiment else {FIRST: THRESHOLDS}
    val = read("val", args.data_dir)
    print("Full val")
    results = score_split(train, val, experiment)
    final = evaluate(val, results, thresholds)[FIRST]
    raw = decide(val, results[FIRST], rules=False, thresholds=thresholds[FIRST])
    no_budget = decide(val, results[FIRST], budget=False, thresholds=thresholds[FIRST])
    show("First without adjust", val, raw)
    changes("All rules", val, raw, final)
    changes("Budget and offer rules in Realty/Services", val, no_budget, final)


if __name__ == "__main__":
    main()

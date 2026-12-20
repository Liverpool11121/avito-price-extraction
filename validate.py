import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from evaluation import metrics
from main import default_data_dir
from model import THRESHOLDS, decide, fit, scores
from prices import NONE, clean_train, read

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


def pooled_oof(train, n=4):
    chats, parts = [], []
    for i, (tr, held) in enumerate(folds(train, n), 1):
        print(f"Fold {i}/{n} | train {len(tr)} | held out {len(held)}", flush=True)
        parts.append(scores(fit(tr), held))
        chats.extend(held)
    values = np.concatenate(parts)
    selected = calibrate(chats, decide(chats, values))
    print("Selected on pooled OOF", selected)
    show("Pooled OOF", chats, decide(chats, values, thresholds=selected))
    return selected


def nested(train):
    chats, decisions = [], []
    for i, (tr, held) in enumerate(folds(train), 1):
        learn, tune = next(folds(tr))
        thresholds = calibrate(tune, decide(tune, scores(fit(learn), tune)))
        print(f"Fold {i} | {thresholds}", flush=True)
        result = decide(held, scores(fit(tr), held), thresholds=thresholds)
        show("Held out", held, result)
        chats.extend(held)
        decisions.extend(result)
    show("Nested", chats, decisions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--mode", choices=("oof", "val", "nested"), default="oof")
    parser.add_argument("--folds", type=int, choices=(2, 4), default=4, help="Folds for oof")
    args = parser.parse_args()
    train = clean_train(read("train", args.data_dir))
    if args.mode == "nested":
        return nested(train)
    if args.mode == "oof":
        return pooled_oof(train, args.folds)

    val = read("val", args.data_dir)
    values = scores(fit(train), val)
    final = decide(val, values)
    raw = decide(val, values, rules=False)
    show("TF-IDF + LR + CatBoost", val, final)
    show("Without rules", val, raw)
    changes("All rules", val, raw, final)
    changes("Budget rules", val, decide(val, values, budget=False), final)


if __name__ == "__main__":
    main()

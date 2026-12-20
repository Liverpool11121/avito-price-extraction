from collections import defaultdict
from dataclasses import replace

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from evaluation import report
from main import fit, score
from prices import NONE, clean_train, read
from stepik import decide, predict

REFERENCE = {"Goods": .50, "Transport": .35, "Realty": .55, "Services": .35}


def folds(chats, n_splits=2):
    strata = [f"{c.vertical}/{c.target != NONE}" for c in chats]
    groups = [c.id for c in chats]
    splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=42)
    for tr, held in splitter.split(chats, strata, groups):
        yield [chats[i] for i in tr], [chats[i] for i in held]


def calibrate(chats, decisions, *, fast):
    thresholds = {}
    for v, initial in REFERENCE.items():
        subset = [(c.target, d.span, d.score) for c, d in zip(chats, decisions, strict=True)
                  if c.vertical == v]
        gold, best, confidence = map(np.asarray, zip(*subset))
        positives = gold != NONE

        def f1(t):
            detected = confidence >= t
            correct = detected & positives & (gold == best)
            return 2 * correct.sum() / (positives.sum() + detected.sum())

        grid = [i / 100 for i in range(20, 66, 5)] if fast else [round(initial + d, 2) for d in (-.05, 0, .05)]
        thresholds[v] = max(grid, key=f1)
    return thresholds


def compare(chats, results):
    target = np.array([c.target for c in chats])
    fast_correct = np.array(results["Fast"]) == target
    for name, answers in results.items():
        report(name, chats, answers)
        correct = np.array(answers) == target
        print("vs fast | fixed", sum(~fast_correct & correct), "| lost", sum(fast_correct & ~correct))


def main():
    train = clean_train(read("train"))
    all_chats, all_results = [], defaultdict(list)
    fast, full = [], []
    for number, (tr, held) in enumerate(folds(train), start=1):
        print(f"Fold {number} | train {len(tr)} | held out {len(held)}", flush=True)
        models = fit(tr, with_qa=True, save=False)
        scores = score(models, held)
        del models
        fast.extend(decide(held, scores.fast()))
        full.extend(decide(held, scores))
        results = {
            "Fast": predict(held, scores.fast(), thresholds=REFERENCE),
            "Without QA": predict(held, replace(scores, qa=None), thresholds=REFERENCE),
            "Full": predict(held, scores, thresholds=REFERENCE),
            "Without rules": predict(held, scores, rules=False, thresholds=REFERENCE),
            "Fast calibrated": predict(held, scores.fast()),
            "Ranker calibrated": predict(held, replace(scores, qa=None)),
            "Full calibrated": predict(held, scores),
        }
        compare(held, results)
        all_chats.extend(held)
        for key, answers in results.items():
            all_results[key].extend(answers)
    print("Pooled OOF")
    compare(all_chats, all_results)
    print("Fast thresholds", calibrate(all_chats, fast, fast=True))
    print("Full thresholds", calibrate(all_chats, full, fast=False))


if __name__ == "__main__":
    main()

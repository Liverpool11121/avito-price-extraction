import argparse
from pathlib import Path

from ensemble import dialogue_scores
from model import fit, scores
from prices import ROOT, clean_train, read
from validate import evaluate, folds, tune


def variants(train, held):
    first = scores(fit(train), held)
    second = dialogue_scores(train, held)
    return {f"Dialogue weight {w}": (1 - w) * first + w * second for w in (0, .2, .5, .75, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    train = clean_train(read("train", args.data_dir))
    chats, results = [], {}
    for learn, held in folds(train, 2):
        chats.extend(held)
        for label, values in variants(learn, held).items():
            results.setdefault(label, []).extend(values)
    thresholds = tune(chats, results)
    print("Selected on train", thresholds)
    evaluate(chats, results, thresholds)
    val = read("val", args.data_dir)
    print("Validation")
    evaluate(val, variants(train, val), thresholds)


if __name__ == "__main__":
    main()

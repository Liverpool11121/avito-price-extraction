import argparse
from pathlib import Path

from evaluation import report
from model import THRESHOLDS, decide
from prices import ROOT, clean_train, read

from text_features import fit_text, text_scores
from validate import calibrate

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    train = clean_train(read("train", args.data_dir))
    val = read("val", args.data_dir)
    oof, models = fit_text(train)
    thresholds = calibrate(train, decide(train, oof, rules=False))
    print("Selected on train", thresholds)
    values = text_scores(models, val)
    for name, limits in [("Fixed", dict.fromkeys(THRESHOLDS, .5)), ("Tuned", thresholds)]:
        decisions = decide(val, values, rules=False, thresholds=limits)
        report(name, val, [d.answer for d in decisions])


if __name__ == "__main__":
    main()

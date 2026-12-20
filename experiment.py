import argparse
from pathlib import Path

import numpy as np

from evaluation import report
from model import decide
from prices import ROOT, clean_train, read

from ensemble import dialogue_matrix
from evaluation import labels
from model import boost, rivals
from text_features import fit_text, text_scores

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    train = clean_train(read("train", args.data_dir))
    val = read("val", args.data_dir)
    oof, text = fit_text(train)
    x = dialogue_matrix(train)
    held = dialogue_matrix(val)
    train_gap = [row[3] for row in rivals(train, oof)]
    val_gap = [row[3] for row in rivals(val, text_scores(text, val))]
    variants = [
        ("Dialogue", x, held),
        ("Dialogue + gap", np.column_stack((x, train_gap)), np.column_stack((held, val_gap))),
    ]
    for name, a, b in variants:
        models = boost(a, labels(train), 450)
        values = np.mean([m.predict_proba(b)[:, 1] for m in models], axis=0)
        report(name, val, [d.answer for d in decide(val, values)])


if __name__ == "__main__":
    main()

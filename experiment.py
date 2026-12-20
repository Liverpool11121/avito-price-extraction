import argparse
from pathlib import Path

import numpy as np

from evaluation import report
from model import decide
from prices import ROOT, clean_train, read

from ensemble import dialogue_matrix
from evaluation import labels
from model import boost

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    train = clean_train(read("train", args.data_dir))
    val = read("val", args.data_dir)
    services = [c for c in train if c.vertical == "Services"]
    held = [c for c in val if c.vertical == "Services"]
    x = dialogue_matrix(held)
    predictions = []
    for name, subset, iterations in [("All", train, 450), ("Services", services, 280)]:
        models = boost(dialogue_matrix(subset), labels(subset), iterations)
        values = np.mean([m.predict_proba(x)[:, 1] for m in models], axis=0)
        predictions.append(values)
        report(name, held, [d.answer for d in decide(held, values)])
    mixed = np.mean(predictions, axis=0)
    report("Equal weights", held, [d.answer for d in decide(held, mixed)])


if __name__ == "__main__":
    main()

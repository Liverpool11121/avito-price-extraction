import argparse
from pathlib import Path

import numpy as np

from evaluation import report
from model import decide
from prices import NONE, ROOT, clean_train, read

from model import fit, scores

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    train = clean_train(read("train", args.data_dir))
    val = read("val", args.data_dir)
    p = scores(fit(train), val)
    decisions = decide(val, p)
    report("Per vertical", val, [d.answer for d in decisions])
    for cutoff in (.30, .35, .40, .45, .50, .55):
        answers = [d.span if d.score >= cutoff else NONE for d in decisions]
        report(f"Fixed {cutoff}", val, answers)
    offset = 0
    mass = []
    for c in val:
        end = offset + len(c.candidates)
        mass.append(1 - np.prod(1 - p[offset:end]))
        offset = end
    for weight in (.5, 1.):
        answers = [d.span if (1 - weight) * d.score + weight * m >= d.threshold else NONE
                   for d, m in zip(decisions, mass, strict=True)]
        report(f"Combined confidence {weight}", val, answers)


if __name__ == "__main__":
    main()

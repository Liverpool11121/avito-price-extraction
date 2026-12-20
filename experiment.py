import argparse
from pathlib import Path

from evaluation import report
from model import decide
from prices import ROOT, clean_train, read

from model import fit, scores
from validate import changes

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    train = clean_train(read("train", args.data_dir))
    val = read("val", args.data_dir)
    p = scores(fit(train), val)
    final = decide(val, p)
    report("All rules", val, [d.answer for d in final])
    for name, options in [("Without adjust", {"rules": False}), ("Without budget boost", {"budget": False})]:
        rows = decide(val, p, **options)
        report(name, val, [d.answer for d in rows])
        changes("All rules vs " + name, val, rows, final)


if __name__ == "__main__":
    main()

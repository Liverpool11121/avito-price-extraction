import argparse
from pathlib import Path

from evaluation import report
from prices import ROOT, clean_train, read

from model import fit, predict

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    raw = read("train", args.data_dir)
    val = read("val", args.data_dir)
    for name, data in [("Raw", raw), ("Cleaned", clean_train(raw))]:
        answers = [d.answer for d in predict(fit(data), val)]
        report(name, val, answers)


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path
from time import perf_counter

from evaluation import diagnose, report, write_errors
from model import fit, predict
from prices import NONE, ROOT, clean_train, read, submit


def default_data_dir():
    local = ROOT / "data"
    return local if local.is_dir() else ROOT.parent / "data"


def same_file(a, b):
    return a.resolve() == b.resolve() or (a.exists() and b.exists() and a.samefile(b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--output", type=Path, default=ROOT / "answer.csv")
    parser.add_argument("--errors", type=Path, help="Optional validation error report")
    parser.add_argument("--cases", nargs="+", help="Inspect val predictions for these chat IDs")
    args = parser.parse_args()
    has_val = (args.data_dir / "val.csv").is_file()
    if (args.errors or args.cases) and not has_val:
        parser.error("--errors and --cases require val.csv")
    if args.errors and same_file(args.errors, args.output):
        parser.error("--errors and --output must be different files")
    for path in (args.output, args.errors):
        for split in ("train", "val", "test"):
            source = args.data_dir / f"{split}.csv"
            if path and same_file(path, source):
                parser.error(f"Cannot overwrite input file {source}")

    start = perf_counter()
    train = clean_train(read("train", args.data_dir))
    test = read("test", args.data_dir)
    print("Training TF-IDF, logistic regression and CatBoost...", flush=True)
    models = fit(train)
    print(f"Training and data loading: {perf_counter() - start:.1f} s")
    if has_val:
        val = read("val", args.data_dir)
        report("Always NONE", val, [NONE] * len(val))
        report("Last candidate", val, [c.candidates[-1].text if c.candidates else NONE for c in val])
        decisions = predict(models, val)
        report("TF-IDF + LR + CatBoost", val, [d.answer for d in decisions])
        if args.cases or args.errors:
            diagnose(val, decisions, args.cases or [])
        if args.errors:
            write_errors(args.errors, val, decisions)

    answers = [d.answer for d in predict(models, test)]
    submit(test, answers, args.output)
    print(f"Saved {len(answers)} answers to {args.output} ({answers.count(NONE)} NONE)")


if __name__ == "__main__":
    main()

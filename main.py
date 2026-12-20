import argparse
from pathlib import Path
from time import perf_counter

from evaluation import report, write_errors
from model import fit, predict
from prices import NONE, ROOT, clean_train, read, submit


def default_data_dir():
    local = ROOT / "data"
    return local if local.is_dir() else ROOT.parent / "data"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--output", type=Path, default=ROOT / "answer.csv")
    parser.add_argument("--errors", type=Path, help="Optional validation error report")
    args = parser.parse_args()
    has_val = (args.data_dir / "val.csv").is_file()
    if args.errors and not has_val:
        parser.error("--errors requires val.csv")
    if args.errors and args.errors.resolve() == args.output.resolve():
        parser.error("--errors and --output must be different files")

    for path in (args.output, args.errors):
        for split in ("train", "val", "test"):
            source = args.data_dir / f"{split}.csv"
            if path and (path.resolve() == source.resolve() or
                         (source.exists() and path.exists() and path.samefile(source))):
                parser.error(f"Cannot overwrite {source}")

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
        if args.errors:
            write_errors(args.errors, val, decisions)

    answers = [d.answer for d in predict(models, test)]
    submit(test, answers, args.output)
    print(f"Saved {len(answers)} answers to {args.output} ({answers.count(NONE)} NONE)")


if __name__ == "__main__":
    main()

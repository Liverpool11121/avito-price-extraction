import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from baseline import predict_last, predict_none
from evaluation import report, write_errors
from prices import ROOT, clean_train, read, submit
from ranker import fit_rank, rank_scores
from stepik import FULL_THRESHOLDS, Scores, candidate_order, decide, predict


def fit(train, *, fast=False, reuse=False, save=True, with_qa=False):
    nets = None
    if not fast:
        from neural import CHECKPOINT, train_neural
        nets = train_neural(train, reuse=reuse, with_qa=with_qa, checkpoint=CHECKPOINT if save else None)
    print("Training TF-IDF and CatBoost", flush=True)
    return fit_rank(train, fast=fast), nets


def score(models, chats):
    trees, nets = models
    order = candidate_order(chats)
    arrays = rank_scores(trees, chats)
    if nets is not None:
        from neural import neural_scores
        arrays.update(neural_scores(nets, chats))
    return Scores(order=order, **arrays)


def evaluate(val, scores, errors):
    report("Always NONE", val, predict_none(val))
    report("Last candidate", val, predict_last(val))
    fast = predict(val, scores.fast())
    report("Fast", val, fast)
    if scores.bert is not None:
        report("Fast, same thresholds", val, predict(val, scores.fast(), thresholds=FULL_THRESHOLDS))
        report("Ranker", val, predict(val, replace(scores, qa=None)))
        report("Without rules", val, predict(val, scores, rules=False))
        if scores.qa is not None:
            report("Full", val, predict(val, scores))
    write_errors(errors, val, decide(val, scores), fast)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fast", action="store_true", help="Only TF-IDF and two CatBoost ensembles")
    mode.add_argument("--full", action="store_true", help="Add extractive QA to the RuBERT ranker")
    parser.add_argument("--reuse-bert", action="store_true", help="Require compatible cached neural weights")
    parser.add_argument("--output", type=Path, help="Defaults to answer.csv, answer_fast.csv or answer_full.csv")
    parser.add_argument("--errors", type=Path, help="Path to the validation error report")
    args = parser.parse_args()
    if args.fast and args.reuse_bert:
        parser.error("--fast does not use BERT")
    suffix = "_fast" if args.fast else "_full" if args.full else ""
    output = args.output.resolve() if args.output else ROOT / f"answer{suffix}.csv"
    errors = args.errors or output.with_name(f"val_errors{suffix}.csv")
    if output.resolve() == errors.resolve():
        parser.error("--output and --errors must refer to different files")

    for path in (output, errors):
        for split in ("train", "val", "test"):
            source = ROOT / "data" / f"{split}.csv"
            if path.resolve() == source.resolve() or (source.exists() and path.exists() and path.samefile(source)):
                parser.error(f"Cannot overwrite {source}")

    train = clean_train(read("train"))
    val, test = read("val"), read("test")
    start = perf_counter()
    models = fit(train, fast=args.fast, reuse=args.reuse_bert, with_qa=args.full)
    print(f"Fit {perf_counter() - start:.1f} s")
    evaluate(val, score(models, val), errors)
    start = perf_counter()
    scores = score(models, test)
    answers = predict(test, scores)
    seconds = perf_counter() - start
    print(f"Test inference {seconds:.2f} s ({seconds * 1000 / max(len(test), 1):.2f} s per 1000 chats)")
    submit(test, answers, output)
    print(f"{output} | {len(answers)} chats | errors in {errors}")


if __name__ == "__main__":
    main()

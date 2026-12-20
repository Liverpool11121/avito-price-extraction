import argparse
from pathlib import Path

import numpy as np

from model import decide
from prices import NONE, ROOT, clean_train, read

from catboost import CatBoostClassifier, CatBoostRanker
from evaluation import labels
from features import features

def matrix(chats):
    return np.asarray([row for c in chats for row in features(c)], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    train = clean_train(read("train", args.data_dir))
    val = read("val", args.data_dir)
    train = [c for c in train if len(c.candidates) > 1 and any(a.text == c.target for a in c.candidates)]
    val = [c for c in val if c.target != NONE and len(c.candidates) > 1]
    ids = np.repeat(np.arange(len(train)), [len(c.candidates) for c in train])
    x, y = matrix(train), labels(train)
    held = matrix(val)
    options = dict(iterations=200, depth=5, learning_rate=.07, random_seed=42,
                   thread_count=4, allow_writing_files=False, verbose=False)
    for loss in ("Logloss", "QuerySoftMax", "PairLogit"):
        if loss == "Logloss":
            model = CatBoostClassifier(**options).fit(x, y)
            scores = model.predict_proba(held)[:, 1]
        else:
            model = CatBoostRanker(loss_function=loss, **options).fit(x, y, group_id=ids)
            scores = model.predict(held)
        decisions = decide(val, scores, rules=False)
        correct = sum(d.span == c.target for c, d in zip(val, decisions, strict=True))
        print(f"{loss} | top-1 {correct}/{len(val)} = {correct / len(val):.2%}")


if __name__ == "__main__":
    main()

import argparse
import re
from pathlib import Path

import numpy as np

from evaluation import report
from model import decide
from prices import ROOT, clean_train, read

from catboost import CatBoostClassifier, Pool
from ensemble import dialogue_matrix
from evaluation import labels
from model import SEEDS

WORD = re.compile(r"[а-яёa-z]+|\d+|[?!₽%]", re.I)


def short(text, index):
    words = WORD.findall(text.lower())
    if not words:
        return "_"
    return "NUM" if words[index].isdigit() else words[index][:5]


def context(c, a):
    msg = c.messages[a.turn]["text"]
    before = c.messages[a.turn - 1]["text"] if a.turn else ""
    after = c.messages[a.turn + 1]["text"] if a.turn + 1 < len(c.messages) else ""
    return [short(msg[:a.start][-60:], -1), short(msg[a.end:][:60], 0),
            short(before[-60:], -1), short(after[:60], 0)]


def pool(chats):
    nums = dialogue_matrix(chats).astype(np.float32)
    words = [context(c, a) for c in chats for a in c.candidates]
    rows = [x.tolist() + w for x, w in zip(nums, words, strict=True)]
    return Pool(rows, label=labels(chats), cat_features=list(range(nums.shape[1], nums.shape[1] + 4)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    train = clean_train(read("train", args.data_dir))
    val = read("val", args.data_dir)
    x, held = pool(train), pool(val)
    predictions = []
    for seed in SEEDS:
        model = CatBoostClassifier(iterations=450, depth=6, learning_rate=.075, random_seed=seed,
                                   thread_count=4, allow_writing_files=False, verbose=False, max_ctr_complexity=1)
        model.fit(x)
        predictions.append(model.predict_proba(held)[:, 1])
    values = np.mean(predictions, axis=0)
    report("Local words", val, [d.answer for d in decide(val, values)])


if __name__ == "__main__":
    main()

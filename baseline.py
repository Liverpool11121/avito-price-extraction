import numpy as np

from evaluation import report
from prices import NONE, read, submit


def predict_none(chats):
    return np.full(len(chats), NONE)


def predict_last(chats):
    return np.array([c.candidates[-1].text if c.candidates else NONE for c in chats], dtype=str)


if __name__ == "__main__":
    val = read("val")
    report("Always NONE", val, predict_none(val))
    report("Last candidate", val, predict_last(val))
    test = read("test")
    submit(test, predict_none(test), "baseline_none.csv")

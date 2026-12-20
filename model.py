from typing import NamedTuple

import numpy as np
from catboost import CatBoostClassifier

from evaluation import labels
from features import features
from prices import NONE
from rules import adjust


THRESHOLDS = {"Goods": .45, "Transport": .40, "Realty": .45, "Services": .30}
SEEDS = (42, 24, 77)


def matrix(chats):
    return np.asarray([row for chat in chats for row in features(chat)], dtype=np.float32)


def fit(train):
    x = matrix(train)
    y = labels(train)
    models = []
    for seed in SEEDS:
        model = CatBoostClassifier(
            iterations=450, depth=6, learning_rate=.075, random_seed=seed,
            thread_count=4, allow_writing_files=False, verbose=False,
        )
        model.fit(x, y)
        models.append(model)
    return models


def scores(models, chats):
    if not any(chat.candidates for chat in chats):
        return np.empty(0)
    x = matrix(chats)
    return np.mean([model.predict_proba(x)[:, 1] for model in models], axis=0)


class Decision(NamedTuple):
    answer: str
    span: str
    raw: float
    score: float
    threshold: float


def decide(chats, probabilities):
    n = sum(len(c.candidates) for c in chats)
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (n,) or not np.isfinite(probabilities).all():
        raise ValueError("Expected one finite probability per candidate")

    result = []
    stream = iter(probabilities)
    for chat in chats:
        threshold = THRESHOLDS[chat.vertical]
        best = Decision(NONE, NONE, 0., 0., threshold)
        for span in chat.candidates:
            raw = float(next(stream))
            value = adjust(chat, span, raw)
            if best.span == NONE or value > best.score:
                answer = span.text if value >= threshold else NONE
                best = Decision(answer, span.text, raw, value, threshold)
        result.append(best)
    return result


def predict(models, chats):
    return decide(chats, scores(models, chats))

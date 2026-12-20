from typing import NamedTuple

import numpy as np
from catboost import CatBoostClassifier

from amounts import parse_amount, ratio
from evaluation import labels
from features import features
from prices import NONE
from rules import adjust
from text_features import fit_text, text_scores


THRESHOLDS = {"Goods": .50, "Transport": .50, "Realty": .50, "Services": .35}
SEEDS = (42, 24, 77)


def rivals(chats, probabilities):
    stream = iter(probabilities)
    for chat in chats:
        spans = chat.candidates
        pairs = [(next(stream), a) for a in spans]
        for p, a in pairs:
            alt = max((q for q, b in pairs if b[:2] == a[:2] and b != a), default=0)
            q, other = max(((q, b) for q, b in pairs if b[:2] != a[:2]), default=(0, None))
            relative = ratio(parse_amount(a.text), parse_amount(other.text)) if other else 0
            yield [p, alt, q, p - q, relative, a.turn - other.turn if other else 0]


def matrix(chats, probabilities):
    rows = [row for chat in chats for row in features(chat)]
    return np.column_stack((np.asarray(rows, dtype=np.float32), list(rivals(chats, probabilities))))


def boost(x, y, iterations):
    models = []
    for seed in SEEDS:
        model = CatBoostClassifier(
            iterations=iterations, depth=6, learning_rate=.075, random_seed=seed,
            thread_count=4, allow_writing_files=False, verbose=False,
        )
        model.fit(x, y)
        models.append(model)
    return models


def fit(train):
    oof, text = fit_text(train)
    return text, boost(matrix(train, oof), labels(train), 350)


def scores(models, chats):
    if not any(chat.candidates for chat in chats):
        return np.empty(0)
    text, rankers = models
    x = matrix(chats, text_scores(text, chats))
    return np.mean([m.predict_proba(x)[:, 1] for m in rankers], axis=0)


class Decision(NamedTuple):
    answer: str
    span: str
    raw: float
    score: float
    threshold: float


def decide(chats, probabilities, *, rules=True, budget=True, thresholds=THRESHOLDS):
    n = sum(len(c.candidates) for c in chats)
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (n,) or not np.isfinite(probabilities).all():
        raise ValueError("Expected one finite probability per candidate")

    result = []
    stream = iter(probabilities)
    for chat in chats:
        threshold = thresholds[chat.vertical]
        best = Decision(NONE, NONE, 0., 0., threshold)
        for span in chat.candidates:
            raw = float(next(stream))
            value = adjust(chat, span, raw, budget=budget) if rules else raw
            if best.span == NONE or value > best.score:
                answer = span.text if value >= threshold else NONE
                best = Decision(answer, span.text, raw, value, threshold)
        result.append(best)
    return result


def predict(models, chats):
    return decide(chats, scores(models, chats))

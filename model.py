from typing import NamedTuple

import numpy as np
from catboost import CatBoostClassifier

from evaluation import labels
from features import features, parse_amount, ratio
from prices import NONE
from rules import adjust
from text_features import fit_text, text_scores


THRESHOLDS = {"Goods": .40, "Transport": .45, "Realty": .45, "Services": .30}
SEEDS = (42, 24, 77)


def rivals(chats, probabilities):
    stream = iter(probabilities)
    for chat in chats:
        spans = chat.candidates
        pairs = [(next(stream), a) for a in spans]
        for p, a in pairs:
            alt = max((q for q, b in pairs if b[:2] == a[:2] and b != a), default=0)
            q, other = max(((q, b) for q, b in pairs if b[:2] != a[:2]), default=(0, None))
            relative = ratio(parse_amount(a.text)[0], parse_amount(other.text)[0]) if other else 0
            yield [p, alt, q, p - q, relative, a.turn - other.turn if other else 0]


def matrices(chats, probabilities):
    base, dialogue = zip(*(row for chat in chats for row in features(chat)))
    x = np.asarray(base, dtype=np.float32)
    return np.column_stack((x, list(rivals(chats, probabilities)))), np.column_stack((x, dialogue))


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
    stacked, extended = matrices(train, oof)
    y = labels(train)
    return text, boost(stacked, y, 350), boost(extended, y, 450)


def scores(models, chats):
    if not any(chat.candidates for chat in chats):
        return np.empty(0)
    text, rankers, dialogue_rankers = models
    stacked, extended = matrices(chats, text_scores(text, chats))
    p = np.mean([m.predict_proba(stacked)[:, 1] for m in rankers], axis=0)
    q = np.mean([m.predict_proba(extended)[:, 1] for m in dialogue_rankers], axis=0)
    vertical = np.array([c.vertical for c in chats for _ in c.candidates])
    return np.select([vertical == "Services", vertical == "Goods"], [q, .8 * p + .2 * q], default=p)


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

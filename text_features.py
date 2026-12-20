import re

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from evaluation import labels
from prices import MASK


def local(c, a):
    i = a.turn
    msg = c.messages[i]["text"]
    before = c.messages[i - 1]["text"][-70:] if i else ""
    after = c.messages[i + 1]["text"][:85] if i + 1 < len(c.messages) else ""
    left, right = msg[:a.start][-75:], msg[a.end:][:75]
    size = re.sub(r"\d", "0", a.text)
    return (MASK.sub(" ", f"{c.vertical} {left} цена {size} конец {right}"),
            MASK.sub(" ", f"{before} начало {left} цена {right} ответ {after}"))


BLOCKS = [("word", (1, 2), 1), ("char", (3, 5), 0), ("char", (3, 4), 1)]


def contexts(chats):
    return [local(c, a) for c in chats for a in c.candidates]


def transform(texts, vectorizers):
    return hstack([vec.transform(row[i] for row in texts)
                   for vec, (_, _, i) in zip(vectorizers, BLOCKS, strict=True)], format="csr")


def fit_text(train):
    texts = contexts(train)
    target = labels(train)
    groups = [c.id for c in train for _ in c.candidates]
    oof = np.empty(len(target))
    models = []
    for tr, held in GroupKFold(4).split(texts, target, groups):
        vectors, blocks = [], []
        for analyzer, span, i in BLOCKS:
            vec = TfidfVectorizer(analyzer=analyzer, ngram_range=span, min_df=5,
                                  sublinear_tf=True, dtype=np.float32)
            blocks.append(vec.fit_transform(texts[j][i] for j in tr))
            vectors.append(vec)
        model = LogisticRegression(alpha=.15, max_iter=150, solver="liblinear", tol=.001)
        model.fit(hstack(blocks, format="csr"), target[tr])
        del blocks
        x = transform([texts[j] for j in held], vectors)
        oof[held] = model.predict_proba(x)[:, 1]
        models.append((vectors, model))
    return oof, models


def text_scores(models, chats):
    texts = contexts(chats)
    return np.mean([model.predict_proba(transform(texts, vecs))[:, 1]
                    for vecs, model in models], axis=0)

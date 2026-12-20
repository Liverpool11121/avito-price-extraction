import hashlib
import json
import random
import time
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from evaluation import labels
from prices import MASK, ROOT

CACHE = ROOT / ".cache"
MODEL = CACHE / "rubert-tiny" if (CACHE / "rubert-tiny").exists() else "cointegrated/rubert-tiny"
REVISION = "5441c5ea8026d4f6d7505ec004845409f1259fb1"
CATEGORY = {"Transport": "авто", "Goods": "товар", "Realty": "жилье", "Services": "услуги"}


def encode(chats, tokenizer):
    def tokens(text):
        return tokenizer.encode(MASK.sub(" ", text), add_special_tokens=False, verbose=False)

    rows = []
    for c in chats:
        if not c.candidates:
            continue
        category = tokens(CATEGORY[c.vertical])
        msgs = c.messages
        for a in c.candidates:
            i = a.turn
            s = msgs[i]["text"]
            prev = msgs[i - 1]["text"][-80:] if i else ""
            reply = msgs[i + 1]["text"][:90] if i + 1 < len(msgs) else ""
            left = tokens(s[:a.start][-100:])[-16:]
            right = tokens(s[a.end:][:100])[:16]
            sep = tokenizer.sep_token_id
            before = tokens(prev)[-10:] + [sep] if prev else []
            after = [sep] + tokens(reply)[:12] if reply else []
            prefix = [tokenizer.cls_token_id] + category + [sep] + before + left
            ids = prefix + [tokenizer.mask_token_id] + tokens(a.text)[:9] + [sep] + right + after + [sep]
            rows.append((ids, len(prefix)))
    return rows


def batches(rows, size=64):
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    for k in range(0, len(order), size):
        indices = order[k:k + size]
        width = len(rows[indices[-1]][0])
        x = [rows[i][0] + [0] * (width - len(rows[i][0])) for i in indices]
        yield indices, torch.tensor(x), torch.tensor([rows[i][1] for i in indices])


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL, revision=REVISION, add_pooling_layer=False)
        self.bert.embeddings.word_embeddings.requires_grad_(False)
        self.head = nn.Sequential(nn.Dropout(.15), nn.Linear(self.bert.config.hidden_size, 1))

    def forward(self, x, positions):
        hidden = self.bert(x, attention_mask=x.ne(0)).last_hidden_state
        return self.head(hidden[torch.arange(len(x)), positions]).flatten()


@torch.no_grad()
def predict(model, rows):
    model.eval()
    scores = np.zeros(len(rows))
    for indices, x, pos in batches(rows):
        scores[indices] = model(x, pos).sigmoid().numpy()
    return scores


def fit(model, tokenizer, train, epochs):
    start = time.monotonic()
    train_batches = list(batches(encode(train, tokenizer)))
    y = torch.tensor(labels(train), dtype=torch.float32)
    opt = torch.optim.AdamW([{"params": model.bert.parameters(), "lr": 6e-5},
                             {"params": model.head.parameters(), "lr": 5e-4}])

    steps = 3 * len(train_batches)
    scheduler = get_linear_schedule_with_warmup(opt, steps // 12, steps)
    print("batches", len(train_batches), "prepared", round(time.monotonic() - start))
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_batches)
        for step, (indices, x, pos) in enumerate(train_batches, 1):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(model(x, pos), y[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            scheduler.step()
            if step % 100 == 0:
                print(epoch, step, round(time.monotonic() - start), "s")


CHECKPOINT = CACHE / "neural.pt"
CONFIG = {"revision": REVISION, "ranker_epochs": 3, "qa_epochs": 2,
          "ranker_seed": 42, "qa_seed": 17, "version": 1}


def signature(train, tokenizer):
    digest = hashlib.sha256()
    for chat in train:
        digest.update(json.dumps(chat, ensure_ascii=False, sort_keys=True).encode())
    vocab = tokenizer.backend_tokenizer.to_str().encode()
    return dict(CONFIG, train=digest.hexdigest(), tokenizer=hashlib.sha256(vocab).hexdigest())


def train_neural(train, *, reuse=False, checkpoint=CHECKPOINT, with_qa=True):
    from qa import Extractor, encode_qa, fit_qa

    if reuse and (checkpoint is None or not checkpoint.is_file()):
        raise FileNotFoundError(f"Missing {checkpoint}. Run without --reuse-bert to train both networks.")
    torch.set_num_threads(5)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    config = signature(train, tokenizer)
    if reuse:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("Incompatible neural checkpoint. Run without --reuse-bert.")
        if with_qa and "qa" not in saved:
            raise ValueError("No QA weights. Train with --full without --reuse-bert.")

    torch.manual_seed(CONFIG["ranker_seed"])
    random.seed(CONFIG["ranker_seed"])
    ranker = Ranker()
    if reuse:
        ranker.load_state_dict(saved["ranker"])
    else:
        fit(ranker, tokenizer, train, CONFIG["ranker_epochs"])

    qa = None
    if with_qa:
        torch.manual_seed(CONFIG["qa_seed"])
        random.seed(CONFIG["qa_seed"])
        qa = Extractor(deepcopy(ranker.bert))
        if reuse:
            qa.load_state_dict(saved["qa"])
        else:
            rows, _ = encode_qa(train, tokenizer, training=True)
            fit_qa(qa, rows, CONFIG["qa_epochs"])
    if not reuse and checkpoint is not None:
        checkpoint.parent.mkdir(exist_ok=True, parents=True)
        bundle = dict(config=config, ranker=ranker.state_dict())
        if qa is not None:
            bundle["qa"] = qa.state_dict()
        torch.save(bundle, checkpoint)
    return tokenizer, ranker, qa


def neural_scores(models, chats):
    from qa import encode_qa, predict_qa

    tokenizer, ranker, qa = models
    scores = dict(bert=predict(ranker, encode(chats, tokenizer)))
    if qa is not None:
        scores["qa"] = predict_qa(qa, encode_qa(chats, tokenizer))
    return scores

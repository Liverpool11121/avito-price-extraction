import random
import time
from itertools import groupby

import numpy as np
import torch
from torch import nn
from transformers import get_linear_schedule_with_warmup

from neural import CATEGORY, batches
from prices import MASK


def encode_qa(chats, tokenizer, training=False):
    def tokens(text):
        return tokenizer.encode(MASK.sub(" ", text), add_special_tokens=False, verbose=False)

    sep = [tokenizer.sep_token_id]
    questions = {v: [tokenizer.cls_token_id] + tokens(f"{name} за сколько?") + sep
                 for v, name in CATEGORY.items()}
    rows, mapping = [], []
    offset = 0
    for chat in chats:
        msgs = chat.messages
        for i, group in groupby(chat.candidates, key=lambda a: a.turn):
            text = msgs[i]["text"]
            clean = MASK.sub(lambda m: " " * len(m[0]), text)
            encoded = tokenizer(clean, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
            ids, positions = encoded["input_ids"], encoded["offset_mapping"]
            prev = tokens(msgs[i - 1]["text"][-120:])[-14:] + sep if i else []
            after = tokens(msgs[i + 1]["text"][:110])[:12] + sep if i + 1 < len(msgs) else []
            prefix = questions[chat.vertical] + prev
            spans = []
            for a in group:
                start = next(j for j, (_, end) in enumerate(positions) if end > a.start)
                end = next(j for j in range(len(positions) - 1, -1, -1) if positions[j][0] < a.end)
                spans.append((offset, start, end, a.text))
                offset += 1

            while spans:
                lo = max(0, spans[0][1] - 18)
                chunk = []
                for item in spans:
                    if chunk and item[2] >= lo + 62:
                        break
                    chunk.append(item)
                hi = min(len(ids), max(item[2] for item in chunk) + 19)
                spans = spans[len(chunk):]
                seq = prefix + ids[lo:hi] + sep + after
                shift = len(prefix) - lo
                targets = set()
                for k, s, e, price in chunk:
                    mapping.append((k, len(rows), s + shift, e + shift))
                    if training and price == chat.target:
                        targets.add((s + shift, e + shift))
                rows.append((seq, sorted(targets) or [(0, 0)]))
    return rows, np.asarray(mapping)


class Extractor(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.bert = encoder
        self.qa = nn.Sequential(nn.Dropout(.1), nn.Linear(self.bert.config.hidden_size, 2))

    def forward(self, x):
        mask = x.ne(0)
        hidden = self.bert(x, attention_mask=mask).last_hidden_state
        return self.qa(hidden).masked_fill(~mask[:, :, None], -1e4).transpose(1, 2)


@torch.no_grad()
def predict_qa(model, encoded):
    rows, mapping = encoded
    if not rows:
        return np.empty(0)
    model.eval()
    logits = np.zeros((len(rows), 2, max(len(seq) for seq, _ in rows)), dtype=np.float32)
    for indices, x, _ in batches(rows):
        logits[indices, :, :x.shape[1]] = model(x).log_softmax(-1).numpy()
    k, i, start, end = mapping.T
    result = np.zeros(len(mapping))
    result[k] = (logits[i, 0, start] + logits[i, 1, end]) / 2
    return np.exp(result)


def span_loss(logits, targets):
    logp = logits.log_softmax(-1)
    pairs = logp.gather(2, targets.clamp_min(0).transpose(1, 2)).sum(1)
    pairs = pairs.masked_fill(targets[:, :, 0] < 0, -torch.inf)
    return -.5 * pairs.logsumexp(dim=1).mean()


def fit_qa(model, rows, epochs):
    width = max(len(targets) for _, targets in rows)
    rows = [(seq, t + [(-1, -1)] * (width - len(t))) for seq, t in rows]
    train_batches = list(batches(rows))
    optimizer = torch.optim.AdamW([{"params": model.bert.parameters(), "lr": 5e-5},
                                    {"params": model.qa.parameters(), "lr": 5e-4}])
    steps = 3 * len(train_batches)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 12, steps)
    start = time.monotonic()
    print(len(train_batches), "batches", len(rows), "windows")
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_batches)
        for step, (_, x, y) in enumerate(train_batches, 1):
            optimizer.zero_grad()
            logits = model(x)
            loss = span_loss(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            schedule.step()
            if step % 100 == 0:
                print(epoch, step, round(time.monotonic() - start), round(loss.item(), 3))

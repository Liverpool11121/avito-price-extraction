import csv
from collections import Counter

import numpy as np

from prices import NONE


def labels(chats):
    return np.array([a.text == c.target for c in chats for a in c.candidates], dtype=int)


def fraction(num, den):
    return float(num / den) if den else None


def metrics(chats, predictions):
    target = np.asarray([c.target for c in chats], dtype=str)
    vertical = np.asarray([c.vertical for c in chats], dtype=str)
    predictions = np.asarray(predictions, dtype=str)
    if target.shape != predictions.shape:
        raise ValueError("Expected exactly one prediction per dialogue")
    positive = target != NONE
    detected = predictions != NONE
    exact = predictions == target
    tp = positive & detected
    f1 = {}
    for v in np.unique(vertical):
        group = vertical == v
        count = (group & positive).sum() + (group & detected).sum()
        f1[str(v)] = fraction(2 * (exact & positive & group).sum(), count)
    macro = float(np.mean(list(f1.values()))) if f1 and None not in f1.values() else None
    covered = sum(c.target != NONE and any(a.text == c.target for a in c.candidates) for c in chats)
    return dict(n=len(chats), positives=int(positive.sum()), macro=macro, **f1,
                em=fraction(exact.sum(), len(chats)),
                detection_precision=fraction(tp.sum(), detected.sum()),
                detection_recall=fraction(tp.sum(), positive.sum()),
                price_em=fraction((exact & positive).sum(), positive.sum()),
                candidate_recall=fraction(covered, positive.sum()),
                missed=int((positive & ~detected).sum()), wrong_span=int((tp & ~exact).sum()),
                extra=int((detected & ~positive).sum()))


def report(name, chats, predictions):
    def format_value(x):
        if x is None:
            return "n/a"
        return f"{x:.2%}" if isinstance(x, float) else str(x)

    result = metrics(chats, predictions)
    print(name, " ".join(f"{key}={format_value(x)}" for key, x in result.items()), flush=True)
    return result


def error_type(target, answer):
    if target == answer:
        return "ok"
    if target == NONE:
        return "extra"
    return "missed" if answer == NONE else "wrong_span"


def reason(chat, decision):
    if decision.answer == chat.target:
        return "ok"
    if chat.target == NONE:
        return "extra"
    if not any(a.text == chat.target for a in chat.candidates):
        return "no_candidate"
    if decision.span == chat.target:
        return "below_threshold"
    return "wrong_top_rejected" if decision.answer == NONE else "wrong_top_accepted"


def diagnose(chats, decisions, cases):
    causes = Counter()
    totals, exact = Counter(), Counter()
    for c, d in zip(chats, decisions, strict=True):
        cause = reason(c, d)
        if cause != "ok":
            causes[cause] += 1
        if c.target != NONE:
            count = min(4, len({a[:2] for a in c.candidates}))
            totals[count] += 1
            exact[count] += int(cause == "ok")
        if c.id in cases:
            print(f"{c.id} | target={c.target} | best={d.span} | score={d.score:.3f} "
                  f"| threshold={d.threshold:.2f} | answer={d.answer} | {cause}")
    print("Errors", dict(causes))
    for n in sorted(totals):
        print(f"Positions {n}{'+' if n == 4 else ''} | price EM {exact[n]}/{totals[n]} "
              f"({exact[n] / totals[n]:.2%})")


def write_errors(path, chats, decisions):
    fields = ["chat_id", "vertical", "target", "prediction", "error",
              "best_span", "raw_score", "adjusted_score", "threshold", "positions",
              "target_in_candidates", "target_in_buyer", "reason"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for c, d in zip(chats, decisions, strict=True):
            if d.answer == c.target:
                continue
            has_price = c.target != NONE
            covered = any(a.text == c.target for a in c.candidates)
            in_buyer = any(not m["side"] and c.target in m["text"] for m in c.messages)
            writer.writerow([c.id, c.vertical, c.target,
                             d.answer, error_type(c.target, d.answer), d.span, d.raw, d.score,
                             d.threshold, len({a[:2] for a in c.candidates}),
                             int(covered) if has_price else "", int(in_buyer) if has_price else "",
                             reason(c, d)])

import csv
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

ROOT = Path(__file__).parent
NONE = "NONE"

MASK = re.compile(r"<[^<>]+>|\\u[0-9a-fA-F]{4}")
WORDS = (
    r"один|одну|одна(?=\s+(?:тыс|тыщ|сотн))|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"\w+надцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|"
    r"восемьдесят|девяносто|сто|двести|триста|четыреста|[а-я]+сот|"
    r"полтора|полторы|полтинник|сотку|сотня|сотни|сотен|десятку|пят[её]рку|тысяч[ауи]?|тыщу|"
    r"(?:пол)?мил[ль]?ион[аы]?|лям(?:он)?|лимон"
)
NUMBER = r"\d+(?:[.,'’]\d+|[ \xa0\u202f]\d{3}(?!\d))*"
AMOUNT = rf"{NUMBER}|(?<!\w)(?:{WORDS})\b(?:\s+(?:{WORDS})\b)*"

MILLIONS = r"(?:\d+[ \xa0\u202f]*(?:млн|мил|м|лям|миллион)|\b(?:миллион|лям|тысяч))"
THOUSANDS = r"\d+[ \xa0\u202f]*(?:тыс|тысяч[аи]?|тыщ)[ \xa0\u202f]+\d{3}(?!\d)"
AMOUNT = rf"{MILLIONS}[ \xa0\u202f]*{NUMBER}|{THOUSANDS}|{AMOUNT}"
SCALE = r"тр|тыс(?:яч[аиу]?)?|тыщ[аиу]?|т|[кk]{1,2}|млн|мил[ль]?ион(?:а|ов)?|мил|мл|лям(?:а|ов)?|мр|м"
CURRENCY = r"руб(?:лей|ля|ль)?|[рp]|рэ|доллар(?:а|ов)?|евро"
PRICE = re.compile(
    rf"(?P<amount>{AMOUNT})"
    rf"(?P<scale>\s*\.?\s*(?:{SCALE})(?![а-яa-z]))?"
    rf"(?P<currency>\s*\.?\s*(?:(?:{CURRENCY})\b|[₽$€]))?",
    re.I,
)


class Candidate(NamedTuple):
    turn: int
    start: int
    end: int
    text: str


class Chat(NamedTuple):
    id: str
    vertical: str
    messages: list[dict]
    target: str
    candidates: list[Candidate]


PERIOD = re.compile(r"(?:\s*(?:/|в )\s*(?:мес(?:яц)?|час|сутки)|\s*\+\s*(?:ку|коммуналка))\b", re.I)


def extract(messages):
    for i, msg in enumerate(messages):
        if msg["side"]:
            continue
        text = msg["text"]
        masked = MASK.sub(lambda m: "#" * len(m[0]), text)
        for m in PRICE.finditer(masked):
            start, end = m.span()
            yield Candidate(i, start, end, text[start:end])
            if m["scale"] and m["scale"].strip().lower() in {"т", "м", "к"}:
                yield Candidate(i, start, m.end("amount"), m["amount"])
            period = PERIOD.match(masked, end)
            if period:
                yield Candidate(i, start, period.end(), text[start:period.end()])

            if text[end:end + 1] == "." and (m["scale"] or m["currency"] or "." in m[0]):
                yield Candidate(i, start, end + 1, text[start:end + 1])


def read(split, data_dir):
    chats = []
    with (data_dir / f"{split}.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            messages = json.loads(row["payload"])
            chats.append(Chat(row["chat_id"], row["vertical"], messages,
                              row.get("target", NONE), list(extract(messages))))
    return chats


def clean_train(chats):
    unique, conflicts = {}, set()
    for chat in chats:
        first = unique.setdefault(chat.id, chat)
        if first.messages != chat.messages or first.vertical != chat.vertical:
            raise ValueError(f"Different dialogues share chat_id {chat.id}")
        if first.target != chat.target:
            conflicts.add(chat.id)
    print(f"Train: {len(chats)} rows, {len(unique)} IDs, {len(conflicts)} conflicting IDs")
    return [c for c in unique.values() if c.id not in conflicts]


def submit(test, predictions, path=ROOT / "answer.csv"):
    header = ["chat_id", "target_price"]
    rows = []
    for c, prediction in zip(test, predictions, strict=True):
        if not c.id or not prediction or prediction != prediction.strip():
            raise ValueError(f"Empty ID or malformed answer for {c.id}")
        if prediction != NONE:
            if not any(a.text == prediction and not c.messages[a.turn]["side"]
                       and c.messages[a.turn]["text"][a.start:a.end] == prediction
                       for a in c.candidates):
                raise ValueError(f"Invalid buyer price in {c.id}")
        rows.append([c.id, prediction])
    if len(set(c.id for c in test)) != len(rows):
        raise ValueError("Duplicate chat_id")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", newline="", delete=False)
    pending = Path(tmp.name)
    try:
        with tmp:
            csv.writer(tmp).writerows([header, *rows])
        with pending.open(encoding="utf-8", newline="") as f:
            if list(csv.reader(f, strict=True)) != [header, *rows]:
                raise ValueError("CSV does not match test IDs and predictions")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)

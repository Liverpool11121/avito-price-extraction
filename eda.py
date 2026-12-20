import argparse
from collections import Counter
from pathlib import Path

from prices import NONE, ROOT, clean_train, read


def summarize(name, chats):
    prices = [c for c in chats if c.target != NONE]
    print(f"{name} | dialogues={len(chats)} | prices={len(prices)} | NONE={1 - len(prices)/len(chats):.2%}")
    for vertical in sorted({c.vertical for c in chats}):
        section = [c for c in chats if c.vertical == vertical]
        print(vertical, sum(c.target != NONE for c in section), "/", len(section))
    missing = [c for c in prices if not any(not m["side"] and c.target in m["text"] for m in c.messages)]
    seller_only = sum(any(m["side"] and c.target in m["text"] for m in c.messages) for c in missing)
    covered = sum(any(a.text == c.target for a in c.candidates) for c in prices)
    print(f"Verbatim in buyer messages: {len(prices)-len(missing)}/{len(prices)}")
    print(f"Only in seller messages: {seller_only} | absent from both: {len(missing)-seller_only}")
    print(f"Candidate recall: {covered}/{len(prices)} = {covered/len(prices):.2%}")
    positions = Counter(min(4, len({a[:2] for a in c.candidates})) for c in prices)
    print("Positions 0, 1, 2, 3, 4+:", [positions[i] for i in range(5)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    raw = read("train", args.data_dir)
    print("Repeated rows with identical ID and target:", len(raw) - len({(c.id, c.target) for c in raw}))
    train = clean_train(raw)
    val = read("val", args.data_dir)
    print("IDs shared by train and val:", len({c.id for c in train} & {c.id for c in val}))
    summarize("Train", train)
    summarize("Val", val)


if __name__ == "__main__":
    main()

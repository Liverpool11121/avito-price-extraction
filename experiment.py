import argparse
from pathlib import Path

from amounts import parse_amount
from evaluation import report
from prices import NONE, ROOT, read


def biggest(chat):
    if not chat.candidates:
        return NONE
    return max(chat.candidates, key=lambda a: parse_amount(a.text)[0] or 0).text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    val = read("val", args.data_dir)
    report("Always NONE", val, [NONE] * len(val))
    report("Last candidate", val, [c.candidates[-1].text if c.candidates else NONE for c in val])
    report("Largest amount", val, [biggest(c) for c in val])


if __name__ == "__main__":
    main()

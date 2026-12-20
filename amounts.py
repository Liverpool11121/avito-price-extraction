import re

UNITS = "ноль один два три четыре пять шесть семь восемь девять".split()
TEENS = "десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать".split()
TENS = "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split()
HUNDREDS = "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split()
NUMBERS = {word: i for i, word in enumerate(UNITS + TEENS)}
NUMBERS.update({word: 10 * i for i, word in enumerate(TENS, 2)})
NUMBERS.update({word: 100 * i for i, word in enumerate(HUNDREDS, 1)})
NUMBERS.update(одна=1, одну=1, две=2, полтора=1.5, полторы=1.5, полтинник=50, сотку=100,
               десятку=10, пятерку=5, пятёрку=5)
MILLION = re.compile(r"млн|мил[ль]?ион\w*|мил|мл|лям\w*|лимон|мр|м|[кk]{2}")
THOUSAND = re.compile(r"тыс\w*|тыщ\w*|тр|т|[кk]")
MONEY = re.compile(r"[₽$€]|(?:руб\w*|[рp]|доллар\w*|евро)\b", re.I)


def parse_amount(text):
    total, part, scale = 0, None, 1
    text = re.split(r"[/+]|\s+в\s+", text.lower())[0]
    for token in re.findall(r"\d+(?:[.,'’\s]\d+)*|[а-яёa-z]+", text):
        if token == "полмиллиона":
            total += 500_000
            scale = 1_000_000
        elif MILLION.fullmatch(token) or THOUSAND.fullmatch(token):
            scale = 1_000 if THOUSAND.fullmatch(token) else 1_000_000
            total += (1 if part is None else part) * scale
            part = None
        elif token in ("сотня", "сотни", "сотен"):
            part = (part or 1) * 100
        elif token in NUMBERS:
            part = (part or 0) + NUMBERS[token]
        elif token[0].isdigit():
            digits = re.split(r"[.,'’\s]", token)
            if len(digits) == 2 and len(digits[1]) < 3:
                part = float(".".join(digits))
            else:
                part = float("".join(digits)[:15])
        elif not MONEY.fullmatch(token) and token != "рэ":
            return None, None
    if scale == 1_000_000 and part and part < 1000:
        part *= 1_000
    value = total + (part or 0)
    explicit = scale > 1 or MONEY.search(text)
    return value, scale if explicit else None


def ratio(first, second):
    x, sx = first
    y, sy = second
    if not x or not y:
        return 0
    r = x / y
    if sx is not None and sy is not None:
        return r
    while r > 32:
        r /= 1000
    while r < .03125:
        r *= 1000
    return r

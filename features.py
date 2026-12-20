import re

from prices import MASK
from rules import CORRECTION, rejected, superseded

UNITS = "ноль один два три четыре пять шесть семь восемь девять".split()
TEENS = "десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать".split()
TENS = "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split()
HUNDREDS = "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split()
NUMBERS = {word: i for i, word in enumerate(UNITS + TEENS)}
NUMBERS.update({word: 10 * i for i, word in enumerate(TENS, 2)})
NUMBERS.update({word: 100 * i for i, word in enumerate(HUNDREDS, 1)})
NUMBERS.update(одна=1, одну=1, две=2, полтора=1.5, полторы=1.5, полтинник=50, сотку=100,
               десятку=10, полмиллиона=500_000)
MILLION = re.compile(r"млн|мил[ль]?ион\w*|мил|мл|лям\w*|лимон|мр|м|[кk]{2}")
THOUSAND = re.compile(r"тыс\w*|тыщ\w*|тр|т|[кk]")
MONEY = re.compile(r"[₽$€]|(?:руб\w*|[рp]|доллар\w*|евро)\b", re.I)


def parse_amount(text):
    total, part, scale = 0, None, 1
    text = re.split(r"[/+]|\s+в\s+", text.lower())[0]
    for token in re.findall(r"\d+(?:[.,'’\s]\d+)*|[а-яёa-z]+", text):
        if MILLION.fullmatch(token) or THOUSAND.fullmatch(token):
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


def ratio(x, y):
    if not x or not y:
        return 0
    r = x / y
    while r > 32:
        r /= 1000
    while r < .03125:
        r *= 1000
    return r


CUES = [
    r"\bза\s*$", r"\b(до|по|макс\w*|примерно|около|районе|бюджет)\s*$",
    r"предл[оа]ж|предлага|даю|моя цена|дам\b|готов|могу|могла|есть\b",
    r"заб[еи]р|забрал|куп[ил]|возьм|взял|беру|приед|подъед|приех",
    r"отда|отд[оа]ш|отдать|прод[ао]|уступ|рассмо|рассма|расмат",
    r"договор|договорим|торг|интерес|вариант|реально|возможно|получится|можно|давай",
    r"бюджет|макс|край|потолок|на руках|налич|нал\b|денег|деньг|потян|рассчит",
    r"цена|цену|сумм|дорого|стоим|руб|тыс",
    r"скидк|скин|сброс|доплат|обмен|ремонт|доставк|зал[оа]г|взнос|платеж",
    r"сколько|указа|стои[тл]|объявлен|купил|брала?|покупал|предлагают|наш[её]л",
    r"год|лет\b|размер|адрес|этаж|врем|минут|час|пробег|километр|дней",
]
REPLY = [
    r"нет|мало|низк|не отдам|не интерес|не продам|отказ|смешно|не готов|неа\b",
    r"цен|торг|край|миним|дешев|уступ|скин|отдам|продам|дороже|ниже|меньше|руб",
    r"да\b|можно|приезжа|забир|соглас|давайте|хорошо|ладно|готов",
    r"бюджет|какую сумму|сколько|предлож|предлаг|готовы|рассчитыв|рассматр",
    r"\d",
]


def flags(text, patterns):
    return [int(bool(re.search(p, text))) for p in patterns]


def features(chat):
    msgs = chat.messages
    texts = [MASK.sub(" ", m["text"]).lower().strip() for m in msgs]
    spans = chat.candidates
    if not spans:
        return
    values, scales = zip(*(parse_amount(a.text) for a in spans))
    plausible = []
    for span in spans:
        line = msgs[span.turn]["text"].lower()
        plausible.append(not rejected(line[:span.start].rstrip(), line[span.end:].lstrip())
                         and not superseded(chat, span))
    category = [chat.vertical == v for v in ("Goods", "Realty", "Services", "Transport")]
    for j, a in enumerate(spans):
        i = a.turn
        msg = msgs[i]["text"]
        left = MASK.sub(" ", msg[:a.start]).lower().strip()
        right = MASK.sub(" ", msg[a.end:]).lower().strip()
        price = a.text.lower()
        prev = texts[i - 1] if i else ""
        following = texts[i + 1] if i + 1 < len(msgs) else ""
        seller = next((texts[k] for k in range(i + 1, min(i + 4, len(msgs))) if msgs[k]["side"]), "")
        x, scale = values[j], scales[j]

        peers = [v for v, s, ok in zip(values, scales, plausible)
                 if ok and v is not None and (s is None) == (scale is None)]
        others = [ratio(y, x) for b, y in zip(spans, values) if b[:2] != a[:2]]
        comparable = [r for r in others if .5 <= r <= 2]
        digits = re.sub(r"\D", "", price)

        near = left[-36:] + " @ " + right[:36]
        intent = [
            plausible[j], bool(CORRECTION.search(left)),
            *flags(near, [
                r"\bза @|\bдо @|по @|за \d[\d.,]*\s*[-–—] @",
                r"предл[оа]ж|предлагаю|даю|моя цена|дам\b|готов|могу|мог бы",
                r"заб[еи]р|забрал|куп[ил]|возьм|взял|беру|приед|подъед|приех",
                r"отда|отд[оа]ш|отдать|прод[ао]|уступ|рассмо|рассма|расмат|договор",
                r"на рук|всего|хочу|сможем|смогу|улож|рассчит|расчит|рассчи|позвол|налич|готов",
                r"бюджет|предел|не более|потолок|макс|край|выше|больше|финанс|около",
                r"не готов|не заб|не куп|не возь|дорого|наш[её]л|предлагают|стои[тл]",
                r"авито достав|доставка|доставк[ауи]|доплат|скидк|скин|сброс|обмен|взнос",
                r"объявлен|указа|входит|написан|сейчас|цена же|правильно|верно",
                r"@ (?:соток|[а-я]+метр|сотк|метр|кв|процент|руб.*скид|месяц|мин|тыс.*км)",
            ]),
            *flags(price, [r"^(?:0|19\d\d$|20[012]\d$)", r"тысяч|миллион|лям",
                           r"\b(?:сто|двести|триста|четыреста)|[а-я]сот", r"руб|тыс|тр|млн", r"[/+]"]),
            *flags(left, [r"\bза\b.{0,14}$", r"\b(?:до|по|в районе|под|бюджет|около|примерно)\s*$",
                          r"\d[.,\d]*\s*[-–—]\s*$"]),
            *flags(right, [r"^[-–—]\s*\d", r"^(\?|\!|\.|,)?$", r"^(?:руб|тыс|[ктм]\b)", r"^\."]),
            *flags(prev[-100:], CUES[2:8]),
            *flags(seller[:110], [r"неинтерес|дешев|мало|не устро|смешно|не отдам", r"какой|куда|когда"]),
        ]
        position = [
            any(b[:2] == a[:2] and b.end < a.end for b in spans),
            any(b.turn > i and .65 < ratio(y, x) < 1.6 for b, y in zip(spans, values)),
            any(b.turn < i and .65 < ratio(y, x) < 1.6 for b, y in zip(spans, values)),
            *category, len(msgs), i, len(msgs) - i, len(spans), j, len(spans) - j,
            sum(b.turn == i for b in spans),
            any(b[:2] == a[:2] and b.end > a.end for b in spans),
            sum(b.text == a.text for b in spans),
        ]
        value = [
            x or 0, scale or 0, x is not None, scale is not None,
            plausible[j] and x is not None and x == max(peers, default=None),
            len(price), len(digits), len(digits) - len(digits.rstrip("0")),
            *flags(price, [r"[.,]\d", r"\s", r"[₽р$]", r"тыс|т|к", r"м|лям",
                           r"\.$", r"т\.\s*р", r"[а-я]"]),
            len(comparable), min(comparable, default=0), max(comparable, default=0),
            any(r > 1 for r in comparable), any(r < 1 for r in comparable),
        ]
        context = [
            len(left), len(right), len(left + right), len(prev), len(following),
            i > 0 and msgs[i - 1]["side"], i + 1 < len(msgs) and msgs[i + 1]["side"],
            price in prev, price in seller,
            *flags(left, [r"[-–—]\s*$", r"\b(в|на|с|после|к|от|из|по)\s*$",
                          r"^(здравствуй\w*|привет|добры\w* \w+)?[ !.,]*$", r"\d"]),
            *flags(right, [r"^\?", r"\?", r"^[-–—]", r"\d", r"^[:%/]",
                           r"^(шт|м\b|км|см|мм|год|лет|дн|час|раз|ч\b|кв|мин|чел|г\b)"]),
            *flags(left[-65:], CUES), *flags(right[:65], CUES),
            *flags(prev[-100:], REPLY), *flags(seller[:110], REPLY),
            *flags(following[:80], CUES[2:7]),
        ]

        local = left[-45:] + " @ " + right[:45]
        questions = [texts[j] for j in range(max(0, i - 4), i) if msgs[j]["side"]]
        before = " ".join(questions)[-210:]
        after = " ".join(texts[j] for j in range(i + 1, min(len(msgs), i + 4)) if msgs[j]["side"])[:180]
        dialogue = [
            *flags(before, [
                r"бюджет|рассчитыв|какую сумму|какая сумма|цен.*ориент|сколько.*готов|сколько.*заплат",
                r"сколько хотите|сколько просите|за сколько|сколько дадите|ваша цена|предложите",
                r"год|пробег|возраст|метр|площад|этаж|размер|сколько.*(человек|штук)|количество",
                r"миним|максим|край|потолок|торг|предлаг|скидк|ниже",
                r"руб|₽|тыс|стои|цен",
            ]),
            *flags(after, [r"бюджет|маловато|мало|за так|дешев|дорого|сумм|ден[ье]г",
                           r"какой|какую|когда|сколько|уточн|не понял|что именно",
                           r"продано|продал|занято|сдан|снято|заброниров|забрали"]),
            *flags(local, [
                r"бюджет|предел|рассчит|расчет|могу позвол|хотелось бы|ориентир|улож|планир",
                r"макс|край|потолок|последн|миним|не более|больше нет|всего|хочу|цену вижу",
                r"договорим|возможно|можно|реально|получится|интересно|вариант",
                r"готов|смогу|могу|мог бы|хотел|предлагаю|предложу|ищу|хочу",
                r"раньше|уже|вчера|продал|продан|купил|взял|брал|отдал|покупал|уехал",
                r"наш[её]л|нашла|предлагали|предложили|говорят|стоит|стоят|у других|на сайте",
                r"почему|за что|за какую|за какой|правильно|указан|описани|у вас|входит|верно",
                r"за час|сутк|в месяц|за день|за работу|за выезд|за вс[её]|за штуку",
                r"@ (?:руб|тыс|[ркт]\b|млн|₽)|(?:руб|тыс|млн) @",
                r"@ (?:в месяц|/мес|в сутки|\+)|аренд|сня[тл]|квартир|сдач",
                r"(?:^| )за [~+/-]* ?@|(?:^| )по @|до @|около @|ближе к @|районе @",
                r"@ (?:час|шт|дн|мес|км|год|метр|сот|кв|мин|чел|см|мм|гб|года|лет|кг)",
                r"скидк|скин|сброс|рассроч|залог|первонача|доплат|платеж",
                r"дорого|не готов|не могу|не куп|не отдам|не возьму|не заберу",
            ]),
            *flags(price, [r"^0", r"(руб|₽|р\b|[кт]\b|тыс|млн)", r"(\+|/|в месяц)", r"^[12][0-9]{3}$"]),
            bool(digits and re.search(r"(?<!\d)" + digits + r"(?!\d)", before)),
            bool(digits and re.search(r"(?<!\d)" + digits + r"(?!\d)", after)),
            bool(re.search(r"\w$", msg[:a.start])), bool(re.match(r"\w", msg[a.end:])),
            len(digits) >= 9, len(digits.rstrip("0")) / max(len(digits), 1),
        ]
        yield intent + position + value + context + dialogue

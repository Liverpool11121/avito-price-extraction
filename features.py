import re

from amounts import parse_amount, ratio
from prices import MASK
from rules import CORRECTION, rejected, superseded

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
    amounts = [parse_amount(a.text) for a in spans]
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
        x, scale = amounts[j]

        peers = [v for (v, s), ok in zip(amounts, plausible)
                 if ok and v is not None and (s is None) == (scale is None)]
        others = [(b, ratio(y, amounts[j])) for b, y in zip(spans, amounts) if b[:2] != a[:2]]
        comparable = [r for _, r in others if .5 <= r <= 2]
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
            any(b.turn > i and .65 < r < 1.6 for b, r in others),
            any(b.turn < i and .65 < r < 1.6 for b, r in others),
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
        yield intent + position + value + context

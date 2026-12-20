import re

from amounts import parse_amount, ratio

BUDGET = re.compile(
    r"(?:ближе к|в рай[оа]не|в райне|максимум|потолок|ориентир\w*|в пределах|бюджет|цену вижу)"
    r"\W*(?:в|до|примерно|около)?\W*$"
)
OFFER = re.compile(
    r"предлагаю|могу предлож|готов.*(куп|заб|отда)|договорим|договорил|хочу по|на руках|"
    r"бюджет|максимум|минимум|цену вижу|готов.*(?:за|на) @|(?:за|до|по) \d+(?:[.,]\d+)?\s*[-–—] @"
)
PAST = re.compile(r"продан[аоы]?\b|уже (?:продал|купил|уехал|забрал|наш[её]л|нашла)|(?:наш[её]л|нашла) уже")
CORRECTION = re.compile(r"\b(?:ошиб(?:ся|лась)|опечатка|имел[а]? в виду|исправляюсь)\b[^0-9.!?]{0,25}$")
REFUSAL = r"не (?:готов[аы]?(?: купить| брать| забрать| платить)?|куплю|возьму|заберу|потяну|дам)"
FEE = r"(?:доставк[ауи]|доплат[ауые]|скидк[ауи])"
CURRENCY_END = re.compile(r"(?:[₽$€]|руб\w*|[рp]|тр)\.?$")
UNIT = re.compile(r"^(?:соток|метр|кв\b|км|этаж|лет\b|штук|шт\b|минут|час|дней|год|г\b|кг\b|см\b)")
YEAR = re.compile(r"(?:19|20)\d\d")
ASK_BUDGET = re.compile(r"бюджет|рассчитыв|какую сумму|сколько готовы|какая цена")
DIRECT = re.compile(r"\b(?:могу предложить|предлагаю|моя цена|дам|готов (?:купить|забрать) за|"
                    r"заберу за|бюджет|могу дать|на руках|могу отдать|максимум|потолок|"
                    r"рассчитываю на|предложить)\s*$")
BUY = re.compile(r"\b(?:заберу|возьму|куплю|беру|приобрету|могу дать|согласны|отдадите)\b")


def non_price(chat, span, left, right):
    price = span.text.lower()
    if CURRENCY_END.search(price):
        return False
    if UNIT.match(right) or re.match(r"^:\d\d\b", right) or re.search(r"\d{1,2}:$", left):
        return True
    if re.fullmatch(r"\d{1,2}[./]\d{1,2}[./]\d{2,4}", price):
        return True
    if not YEAR.fullmatch(price):
        return False
    prev = chat.messages[span.turn - 1] if span.turn else None
    question = prev["text"].lower() if prev and prev["side"] else ""
    if BUDGET.search(left) or ASK_BUDGET.search(question):
        return False
    return bool(re.search(r"\b(?:год\w*|конца|начала|в|с|после)\W*$", left)
                or re.search(r"\bгод[ау]?\b", question))


def rejected(left, right):
    if re.search(r"\b(?:больше|выше|дороже|свыше|более)\s*$", left):
        return False
    if re.search(rf"\b{REFUSAL}(?: за)?\s*$", left):
        return True
    if re.match(rf"^[, ]*{REFUSAL}\b", right) and not re.search(r"продать|отдать|готовы\s*\?", right[:25]):
        return True
    return bool(re.search(rf"\b{FEE}(?: в размере| стоит)?\s*[:=–-]?\s*$", left)
                or re.match(rf"^(?:за {FEE}|доплаты|скидки)\b", right))


def superseded(chat, span):
    for later in chat.candidates:
        if later[:2] <= span[:2]:
            continue
        msg = chat.messages[later.turn]["text"].lower()
        left, right = msg[:later.start].rstrip(), msg[later.end:].lstrip()
        if later.turn - span.turn > 2 or not CORRECTION.search(left):
            return False
        if non_price(chat, later, left, right) or rejected(left, right):
            return False
        old, new = parse_amount(span.text), parse_amount(later.text)
        if old[1] is None and new[1] is None:
            return bool(old[0] and new[0] and .5 <= new[0] / old[0] <= 2)
        return .5 <= ratio(new, old) <= 2
    return False


def adjust(chat, span, score, *, budget=True):
    text = chat.messages[span.turn]["text"].lower()
    left = text[:span.start].rstrip()[-44:]
    right = text[span.end:].lstrip()[:40]
    local = left + " @ " + right
    price = span.text.lower()

    if rejected(left, right) or superseded(chat, span):
        return 0.
    if non_price(chat, span, left, right):
        return score * .25
    if budget and chat.vertical in ("Services", "Realty"):
        if BUDGET.search(left) and parse_amount(price)[1] is not None:
            score = max(score, min(.45, 5 * score))
        elif BUDGET.search(left) or OFFER.search(local):
            score += min(score, .15)

    identifier = re.search(r"\b(артикул|код|номер|модель|тн вэд|индекс|серия)\W*$", left)
    model = re.search(r"\b[a-z]{2,}[- /]*$", left) and not re.search(r"[₽рк]", price)
    quantity = price in {"один", "одна", "два", "две", "три", "четыре"}
    if identifier or model or quantity or re.fullmatch(r"\d{9,}", price) or PAST.search(local):
        return score * .15
    if re.match(r"^[-–—]\s*\d", right) or (left.endswith("от") and re.match(r"до\s+\d", right)):
        return score * .25
    if chat.vertical in ("Goods", "Transport") and (DIRECT.search(left) or BUY.search(local)):
        return 2 * score / (1 + score)
    return score

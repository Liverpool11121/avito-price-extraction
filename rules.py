import re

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
        if CORRECTION.search(msg[:later.start].rstrip()):
            return True
    return False


def adjust(chat, span, score):
    text = chat.messages[span.turn]["text"].lower()
    left = text[:span.start].rstrip()[-44:]
    right = text[span.end:].lstrip()[:40]
    local = left + " @ " + right
    price = span.text.lower()

    if rejected(left, right) or superseded(chat, span):
        return 0.
    if chat.vertical in ("Services", "Realty"):
        if BUDGET.search(left) and re.search(r"[₽рк]|тыс|млн|миллион", price):
            score = max(score, .45)
        elif BUDGET.search(left) or OFFER.search(local):
            score += .15
        if re.fullmatch(r"(?:19|20)\d\d", price) and re.search(r"\b(?:в|с|до|от|конца|начала|после)\W*$", left):
            score *= .25

    identifier = re.search(r"\b(артикул|код|номер|модель|тн вэд|индекс|серия)\W*$", left)
    model = re.search(r"\b[a-z]{2,}[- /]*$", left) and not re.search(r"[₽рк]", price)
    quantity = price in {"один", "одна", "два", "две", "три", "четыре"}
    if identifier or model or quantity or re.fullmatch(r"\d{9,}", price) or PAST.search(local):
        return score * .15
    unit = re.match(r"^(?:соток|метр|кв\b|км|этаж|лет\b|штук|шт\b|минут|часа|дней)", right)
    if unit and not CURRENCY_END.search(price):
        return score * .25
    if re.match(r"^[-–—]\s*\d", right) or (left.endswith("от") and re.match(r"до\s+\d", right)):
        return score * .25
    return score

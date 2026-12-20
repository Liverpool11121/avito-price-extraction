import re

import numpy as np

from evaluation import labels
from features import features, flags
from model import boost
from prices import MASK


def dialogue_features(chat):
    msgs = chat.messages
    texts = [MASK.sub(" ", m["text"]).lower().strip() for m in msgs]
    for a in chat.candidates:
        i = a.turn
        msg = msgs[i]["text"]
        left = MASK.sub(" ", msg[:a.start]).lower().strip()
        right = MASK.sub(" ", msg[a.end:]).lower().strip()
        price = a.text.lower()
        digits = re.sub(r"\D", "", price)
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
        yield dialogue


def dialogue_matrix(chats):
    rows = [row for chat in chats for row in features(chat)]
    extra = [row for chat in chats for row in dialogue_features(chat)]
    return np.column_stack((np.asarray(rows, dtype=np.float32), extra))


def blend(first, second):
    return .25 * first + .75 * second


def dialogue_scores(train, held):
    if not any(c.candidates for c in held):
        return np.empty(0)
    models = boost(dialogue_matrix(train), labels(train), 450)
    x = dialogue_matrix(held)
    return np.mean([m.predict_proba(x)[:, 1] for m in models], axis=0)


def ensemble_scores(train, held, first):
    return blend(first, dialogue_scores(train, held))

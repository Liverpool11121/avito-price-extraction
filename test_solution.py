import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evaluation import metrics, write_errors
from prices import Chat, NONE, clean_train, extract, submit
from stepik import Scores, candidate_order, decide, predict


def chat(*buyer, seller=None, target=NONE, key="007"):
    messages = [{"text": t, "side": False} for t in buyer]
    if seller:
        messages.append({"text": seller, "side": True})
    return Chat(key, "Goods", messages, target, list(extract(messages)))


def scores(chats, values=None):
    order = candidate_order(chats)
    p = np.ones(len(order)) if values is None else np.asarray(values, dtype=float)
    return Scores(order=order, stacked=p, extended=p)


class PriceTests(unittest.TestCase):
    def test_exact_spelling(self):
        for price in ("шесть сотен", "одна тысяча", "триста сорок тысяч", "1 млн 200 тыс",
                      "12,5к", "1 200 ₽", "13 тысяч", "2 500 РУБЛЕЙ", "5 тыс. р", "50 р"):
            with self.subTest(price=price):
                c = chat(f"Ну максимум {price}?")
                self.assertIn(price, [a.text for a in c.candidates])
                for a in c.candidates:
                    self.assertEqual(a.text, c.messages[a.turn]["text"][a.start:a.end])

    def test_amount_for_comparison_only(self):
        from ranker import amount, parse_amount
        for price, expected in [("1,2 млн", 1_200_000), ("950 тыс", 950_000),
                                ("триста сорок тысяч", 340_000), ("1 млн 200 тыс", 1_200_000),
                                ("шесть сотен", 600), ("одна тысяча", 1000), ("12,5к", 12500)]:
            self.assertEqual(amount(price), expected)
        self.assertIsNone(parse_amount("300")[1])

    def test_rules_with_equal_model_scores(self):
        cases = [
            (chat("Можно обсудить условия покупки утром?", seller="За 14 тысяч отдам"), NONE),
            (chat("За 12,5к заберу", seller="Нет, за 14"), "12,5к"),
            (chat("От 10 до 12 тысяч"), "12 тысяч"),
            (chat("За 18–20 заберу"), "20"),
            (chat("За 4000 не возьму.", "За 3000 могу купить."), "3000"),
            (chat("Больше 500 не дам"), "500"),
            (chat("За 3000 не готовы продать?"), "3000"),
            (chat("470т могу предложить", "Я ошибся, имел в виду 430"), "430"),
            (chat("Доставка 500 рублей"), NONE),
            (chat("Доставка 500, за товар дам 3000"), "3000"),
            (chat("500 за доставку"), NONE),
            (chat("Скидка 1000 рублей"), NONE),
            (chat("Доплата 5000"), NONE),
            (chat("За 500 с доставкой возьму"), "500"),
            (chat("50 шт"), NONE),
            (chat("50 р шт"), "50 р"),
        ]
        for c, expected in cases:
            with self.subTest(c=c.messages):
                self.assertEqual(predict([c], scores([c]))[0], expected)

    def test_conflicting_groups(self):
        a = chat("13 тысяч", target="13 тысяч")
        b = chat("3000", key="008")
        for group in ([a, a._replace(target=NONE)], [a._replace(target=NONE), a]):
            self.assertEqual(clean_train([b, b] + group), [b])

    def test_stepik(self):
        gold = ["13 тысяч", NONE, "8.5к", "шесть сотен", NONE]
        predictions = ["13 тысяч", "1 лям", "8к", NONE, NONE]
        chats = [chat(t, target=t) for t in gold]
        self.assertAlmostEqual(metrics(chats, predictions)["Goods"], 1 / 3)
        for vertical, answers in [("Transport", ["5"]), ("Realty", ["5", "6"]), ("Services", ["5", "6"])]:
            chats += [chat("5", target="5")._replace(vertical=vertical) for _ in answers]
            predictions += answers
        self.assertAlmostEqual(metrics(chats, predictions)["macro"], (1 / 3 + 1 + .5 + .5) / 4)

    def test_empty_metrics_and_bad_scores(self):
        for chats, answers in [([], []), ([chat("Привет")], [NONE])]:
            result = metrics(chats, answers)
            for name in ("macro", "price_em", "detection_precision", "detection_recall"):
                self.assertIsNone(result[name])
        chats = [chat("3000"), chat("4000", key="008")]
        for values in ([1], [1, np.nan], [1, np.inf]):
            with self.assertRaises(ValueError):
                decide(chats, scores(chats, values))
        with self.assertRaises(ValueError):
            decide(chats[::-1], scores(chats))

    def test_replace_stale_csv_and_preserve_on_error(self):
        chats = [chat("За 12,5к заберу"), chat("Привет", key="008", seller="500")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "new" / "answer.csv"
            submit(chats, ["12,5к", NONE], path)
            first = path.read_bytes()
            self.assertIn('007,"12,5к"', first.decode())
            path.write_text("chat_id,target_price\n123,NONE\n")
            submit(chats, ["12,5к", NONE], path)
            self.assertEqual(first, path.read_bytes())
            with path.open(encoding="utf-8", newline="") as f:
                self.assertEqual(list(csv.reader(f)), [["chat_id", "target_price"], ["007", "12,5к"], ["008", NONE]])
            for answers in (["12,5к"], ["", NONE], [NONE, "500"]):
                with self.assertRaises(ValueError):
                    submit(chats, answers, path)
            with self.assertRaises(ValueError):
                submit([chats[0], chats[0]], [NONE, NONE], path)
            with patch.object(Path, "replace", side_effect=PermissionError):
                with self.assertRaises(PermissionError):
                    submit(chats, [NONE, NONE], path)
            self.assertEqual(path.read_bytes(), first)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_error_report(self):
        chats = [chat("За 12,5к заберу", target="12,5к")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "errors.csv"
            predictions = decide(chats, scores(chats, [.1] * len(chats[0].candidates)))
            write_errors(path, chats, predictions, [NONE])
            with path.open(encoding="utf-8", newline="") as f:
                row, = csv.DictReader(f)
            self.assertEqual((row["error"], row["best_span"]), ("missed", "12,5к"))
            self.assertAlmostEqual(float(row["raw_score"]), .1)

    def test_main_always_uses_current_test_even_on_tied_validation(self):
        import main

        one = chat("За 12,5к заберу", target="12,5к")
        data = {"train": [one], "val": [one], "test": [one]}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(main, "ROOT", Path(tmp)),
            patch.object(main, "read", side_effect=data.__getitem__),
            patch.object(main, "fit", return_value=None),
            patch.object(main, "score", side_effect=lambda _, chats: scores(chats)),
            patch("sys.argv", ["main.py"]),
            patch("builtins.print"),
        ):
            main.main()
            path = Path(tmp) / "answer.csv"
            original = path.read_bytes()
            self.assertIn('007,"12,5к"', original.decode())
            data["test"] = [chat("Добрый день, ищу похожий вариант", key="008")]
            main.main()
            self.assertEqual(path.read_text().splitlines(), ["chat_id,target_price", "008,NONE"])
            data["test"] = [one]
            main.main()
            self.assertEqual(path.read_bytes(), original)

    def test_strict_oof_vocabulary(self):
        from sklearn.model_selection import GroupKFold
        from text_features import fit_text


        train = [chat(f"дам 1000 слово{letter}", key=letter, target="1000" if i % 2 else NONE)
                 for i, letter in enumerate("абвгдежз") for _ in range(5)]
        oof, models = fit_text(train)
        self.assertTrue(np.isfinite(oof).all())
        groups = [c.id for c in train]
        folds = GroupKFold(4).split(train, groups=groups)
        for (tr, held), (vectors, _) in zip(folds, models, strict=True):
            vocab = vectors[0].vocabulary_
            self.assertIn("слово" + groups[tr[0]], vocab)
            self.assertNotIn("слово" + groups[held[0]], vocab)

    def test_qa_accepts_alternative_pairs(self):
        import torch
        from qa import span_loss

        logits = torch.zeros(1, 2, 4)
        targets = torch.tensor([[[1, 1], [2, 3], [-1, -1]]])
        self.assertAlmostEqual(span_loss(logits, targets).item(), -.5 * np.log(2 / 16))

    def test_incompatible_cache_fails_before_training(self):
        from neural import train_neural

        with tempfile.TemporaryDirectory() as tmp, patch("neural.AutoTokenizer") as tokenizer:
            path = Path(tmp) / "missing.pt"
            with self.assertRaises(FileNotFoundError):
                train_neural([], reuse=True, checkpoint=path)
            tokenizer.from_pretrained.assert_not_called()
            path.touch()
            tokenizer.from_pretrained.return_value.backend_tokenizer.to_str.return_value = "{}"
            with patch("neural.torch.load", return_value={"config": {}}):
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    train_neural([], reuse=True, checkpoint=path)

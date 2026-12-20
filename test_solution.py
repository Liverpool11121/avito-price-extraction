import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from amounts import parse_amount, ratio
from ensemble import blend
from evaluation import metrics, reason, write_errors
from features import features
from main import main
from model import decide, fit, predict, rivals
from prices import Chat, NONE, clean_train, extract, submit
from rules import superseded
from validate import ENSEMBLE, FIRST, calibrate, folds, tune


def chat(*buyer, seller=None, target=NONE, key="007"):
    messages = [{"text": t, "side": False} for t in buyer]
    if seller:
        messages.append({"text": seller, "side": True})
    return Chat(key, "Goods", messages, target, list(extract(messages)))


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
        for price, expected in [("1,2 млн", 1_200_000), ("950 тыс", 950_000),
                                ("триста сорок тысяч", 340_000), ("1 млн 200 тыс", 1_200_000),
                                ("шесть сотен", 600), ("одна тысяча", 1000), ("12,5к", 12500)]:
            self.assertEqual(parse_amount(price)[0], expected)
        self.assertIsNone(parse_amount("300")[1])

    def test_composite_spans_and_units(self):
        for price, expected in [("1 млн 200 000", 1_200_000), ("1 млн 200\u202f000 ₽", 1_200_000),
                                ("2 тыс 500", 2500), ("2 тыс 500 руб", 2500),
                                ("пятёрку", 5), ("пятерку", 5), ("полмиллиона", 500_000)]:
            with self.subTest(price=price):
                c = chat(f"Предложу {price}!")
                a, = c.candidates
                self.assertEqual(a.text, price)
                self.assertEqual(c.messages[0]["text"][a.start:a.end], price)
                self.assertEqual(parse_amount(a.text)[0], expected)
        self.assertEqual(parse_amount("полмиллиона")[1], 1_000_000)
        million, thousand = parse_amount("1 млн"), parse_amount("1 тыс")
        self.assertEqual(ratio(million, thousand), 1000)
        self.assertEqual(ratio(thousand, million), .001)
        c = chat("1 млн", "1 тыс")
        self.assertEqual([r[4] for r in rivals([c], [.6, .5])], [1000, .001])

    def test_correction_is_local(self):
        for message in ("Ошибся, нужно 2 штуки", "Ошибся, в 15:30", "Опечатка, 2020 год",
                        "Я ошибся, 3 км", "Ошибся, надо 2", "Опечатка, 12.02.2026"):
            with self.subTest(message=message):
                c = chat("За 3000 заберу", message)
                self.assertFalse(superseded(c, c.candidates[0]))
                self.assertEqual(decide([c], np.ones(len(c.candidates)))[0].answer, "3000")
        c = chat("За 3000 куплю", "Или за 4000", "Ошибся, за 3500")
        self.assertEqual([superseded(c, a) for a in c.candidates], [False, True, False])

    def test_offer_order_and_refusal(self):
        for offers in [("За 3000 куплю", "За 4000 куплю"), ("За 3000 куплю", "За 4000 не готов")]:
            for order in (offers, offers[::-1]):
                c = chat(*order)
                scores = [.8 if a.text == "3000" else .95 for a in c.candidates]
                expected = "3000" if "не готов" in offers[1] else "4000"
                self.assertEqual(decide([c], scores)[0].answer, expected)

    def test_budget_and_calendar(self):
        for vertical in ("Services", "Realty"):
            c = chat("до 2000")._replace(vertical=vertical)
            self.assertEqual(decide([c], [.8])[0].answer, "2000")
            messages = [{"text": "На какой бюджет ориентируетесь для этой задачи?", "side": True}, *c.messages]
            reply = c._replace(messages=messages, candidates=list(extract(messages)))
            self.assertEqual(decide([reply], [.8])[0].answer, "2000")
            messages[0]["text"] = "Дом какого года?"
            self.assertEqual(decide([reply], [.8])[0].answer, NONE)
            for msg, score in (("до 2000 года", 1.), ("Бюджет 5000 руб", 0.)):
                c = chat(msg)._replace(vertical=vertical)
                self.assertEqual(decide([c], [score])[0].answer, NONE)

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
                self.assertEqual(decide([c], np.ones(len(c.candidates)))[0].answer, expected)

    def test_conflicting_groups(self):
        a = chat("13 тысяч", target="13 тысяч")
        b = chat("3000", key="008")
        for group in ([a, a._replace(target=NONE)], [a._replace(target=NONE), a]):
            self.assertEqual(clean_train([b, b] + group), [b])

    def test_input_paths_are_protected_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            for name in ("train.csv", "val.csv", "test.csv"):
                (data / name).write_bytes(b"untouched")
            for option in ("--output", "--errors"):
                for source in data.iterdir():
                    path = data / "unused" / ".." / source.name
                    argv = ["main.py", "--data-dir", tmp, option, str(path)]
                    with (self.subTest(argv=argv), patch("sys.argv", argv), patch("main.fit") as fit,
                          patch("sys.stderr", new_callable=io.StringIO) as stderr):
                        with self.assertRaises(SystemExit) as exc:
                            main()
                        self.assertEqual(exc.exception.code, 2)
                        self.assertIn("Cannot overwrite input", stderr.getvalue())
                        fit.assert_not_called()
                        self.assertEqual(source.read_bytes(), b"untouched")

    def test_threshold_search_uses_best_span_and_breaks_ties_downwards(self):
        chats = [chat("3000", target="3000"), chat("4000", key="008")]
        predictions = decide(chats, [.35, .25])
        self.assertEqual(predictions[0].answer, NONE)
        self.assertEqual(calibrate(chats, predictions), {"Goods": .30})

    def test_thresholds_are_selected_separately_for_each_model(self):
        chats = [chat("3000", target="3000"), chat("4000", key="008")]
        thresholds = tune(chats, {FIRST: [.35, .25], ENSEMBLE: [.65, .51]})
        self.assertEqual(thresholds, {FIRST: {"Goods": .30}, ENSEMBLE: {"Goods": .55}})

    def test_main_trains_only_the_group_with_text_scores(self):
        chats = [chat("3000", target="3000"), chat("4000", key="008")]
        oof = np.array([.8, .2])
        with patch("model.fit_text", return_value=(oof, [])), patch("model.boost") as boost:
            fit(chats)
        boost.assert_called_once()
        matrix, labels, iterations = boost.call_args.args
        self.assertEqual(iterations, 350)
        np.testing.assert_array_equal(labels, [1, 0])
        np.testing.assert_array_equal(matrix[:, -6:], list(rivals(chats, oof)))

    def test_blending_and_ablation(self):
        np.testing.assert_allclose(blend(np.array([1., 0.]), np.array([0., 1.])), [.25, .75])
        c = chat("Бюджет 5000 руб")._replace(vertical="Services")
        self.assertEqual(decide([c], [.1])[0].answer, "5000 руб")
        self.assertEqual(decide([c], [.1], budget=False)[0].answer, NONE)
        self.assertEqual(decide([c], [.1], rules=False)[0].answer, NONE)

    def test_outer_folds_hold_out_whole_chats(self):
        chats = [chat("3000", key=str(i), target="3000" if i % 2 else NONE)
                 for i in range(12) for _ in range(2)]
        ids = []
        for tr, held in folds(chats):
            self.assertFalse({c.id for c in tr} & {c.id for c in held})
            ids.extend(c.id for c in held)
        self.assertCountEqual(ids, [c.id for c in chats])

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
                decide(chats, values)
        self.assertEqual(predict([], [chat("Без чисел")])[0].answer, NONE)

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
            predictions = decide(chats, [.1] * len(chats[0].candidates))
            write_errors(path, chats, predictions)
            with path.open(encoding="utf-8", newline="") as f:
                row, = csv.DictReader(f)
            self.assertEqual((row["error"], row["best_span"]), ("missed", "12,5к"))
            self.assertEqual(row["reason"], "below_threshold")
            self.assertAlmostEqual(float(row["raw_score"]), .1)

    def test_error_reasons_distinguish_ranking_from_threshold(self):
        c = chat("3000 или 4000", target="4000")
        for scores, expected in [([.2, .3], "below_threshold"), ([.3, .2], "wrong_top_rejected"),
                                 ([.9, .2], "wrong_top_accepted"), ([.2, .9], "ok")]:
            self.assertEqual(reason(c, decide([c], scores)[0]), expected)
        d = decide([c], [.9, .2])[0]
        self.assertEqual(reason(c._replace(target="7000"), d), "no_candidate")
        self.assertEqual(reason(c._replace(target=NONE), d), "extra")

    def test_features_do_not_depend_on_target(self):
        c = chat("За 2 тыс заберу", "Готов дать 2500", seller="За 2700 отдам")
        self.assertEqual(len(list(features(c))), len(c.candidates))
        self.assertEqual(list(features(c)), list(features(c._replace(target="2500"))))

    def test_text_vocabulary_excludes_held_out_chats(self):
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

    def test_price_rivals_stay_inside_one_chat(self):
        chats = [chat("За 10к заберу", "Максимум 12000"), chat("500", key="008")]
        rows = list(rivals(chats, [.8, .2, .5, .99]))

        np.testing.assert_allclose(rows[0], [.8, .2, .5, .3, 10000 / 12000, -1])
        np.testing.assert_allclose(rows[-1], [.99, 0, 0, .99, 0, 0])

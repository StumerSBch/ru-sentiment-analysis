"""Функциональные проверки на искусственных примерах."""
import unittest
from src.sentiment_05 import load_model, predict, read_csv, classify_rows, export_csv, NAMES


class TestApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()

    def test_single(self):
        p = next(predict(self.model, ["Спасибо за помощь!"]))
        self.assertEqual(set(p), set(NAMES))
        self.assertAlmostEqual(sum(p.values()), 1)
        self.assertEqual(max(p, key=p.get), "speech")

    def test_empty(self):
        for text in ["  \t\n", "\u200b", "x"*5001]:
            with self.assertRaises(ValueError):
                next(predict(self.model, [text]))

    def test_formats(self):
        for d in [",", ";", "\t"]:
            for encoding in ["utf-8-sig", "cp1251"]:
                buf = f'"id"{d}"text"\n1{d}"Да, хорошо!"'.encode(encoding)
                self.assertEqual(read_csv("list.CSV", buf), ["Да, хорошо!"])

    def test_errors(self):
        for name, buf in [("a.xlsx", b"text\nx"), ("a.csv", b""), ("a.csv", b"text"),
                          ("a.csv", b"name\nx"), ("a.csv", b"text,text\na,b"),
                          ("a.csv", b"text\nx,y"), ("a.csv", b'text\n"abc'),
                          ("a.csv", b"text\n"+b"a\n"*10001)]:
            with self.assertRaises(ValueError):
                read_csv(name, buf)

    def test_batch(self):
        rows = ["Привет!", "", "x"*5001, "=1+2", "Спасибо за помощь!"]
        result = classify_rows(self.model, rows)
        self.assertEqual(result["Текст"].tolist(), rows)
        self.assertEqual(result["Ошибка"].ne("").sum(), 2)
        self.assertEqual(result.iloc[-1]["Метка"], "speech")
        csv = export_csv(result).decode("utf-8-sig")
        self.assertIn("'=1+2", csv)
        self.assertIn("p_neutral", csv)

"""Проверка интерфейса и выгрузки приложения без обучения."""
import unittest
from pathlib import Path
import csv, io
from streamlit.testing.v1 import AppTest
from src.sentiment_05 import load_model, read_csv, classify_rows, export_csv

ROOT = Path(__file__).resolve().parents[1]


class Check06(unittest.TestCase):
    def test_interface(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
        self.assertFalse(app.exception or app.error)
        app.button[0].click().run()
        self.assertIn("Пустое сообщение", app.warning[0].value)
        app.text_area[0].set_value("Спасибо за помощь!").run()
        app.button[0].click().run()
        self.assertFalse(app.exception or app.error)
        self.assertEqual(max(app.session_state.last[1], key=app.session_state.last[1].get), "speech")
        app.radio[0].set_value("Файл CSV").run()
        self.assertFalse(app.exception or app.error)
        self.assertTrue(app.button[0].disabled)

    def test_csv_order(self):
        data = (ROOT / "examples/messages.csv").read_bytes()
        rows = read_csv("messages.csv", data)
        rows.insert(2, "")
        frame = classify_rows(load_model(), rows)
        result = list(csv.DictReader(io.StringIO(export_csv(frame).decode("utf-8-sig")), delimiter=";"))
        self.assertEqual([r["Текст"] for r in result], rows)
        self.assertEqual([int(r["№"]) for r in result], list(range(1,7)))
        self.assertEqual(result[2]["Ошибка"], "Пустое сообщение")
        self.assertEqual(result[2]["Метка"], "")

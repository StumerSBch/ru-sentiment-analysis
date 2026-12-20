"""Локальный прогноз и работа с CSV без зависимости от интерфейса."""
import csv
import hashlib
import io
import unicodedata
from pathlib import Path

import joblib
import pandas as pd

MODEL = Path(__file__).resolve().parents[1] / "models" / "best_04.joblib"
SHA256 = "94a28b8187950d0e83bb0511f5c9ca8e36f6e3628a9da684e8ec240b7d4ba356"
NAMES = {"positive": "Позитивная", "neutral": "Нейтральная",
         "negative": "Негативная", "speech": "Речевой акт", "skip": "Неясный текст"}
MAX_LEN = 5000
MAX_ROWS = 10000


def load_model(path=MODEL):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Файл модели отличается от контрольной версии из Colab.")
    model = joblib.load(path)
    if set(model.classes_) != set(NAMES):
        raise ValueError("Неподходящий набор классов.")
    return model


def clean(text):
    if not isinstance(text, str):
        raise ValueError("Введите текст сообщения.")
    text = unicodedata.normalize("NFC", text)
    for symbol in ("\u200b", "\ufeff", "\x00"):
        text = text.replace(symbol, "")
    text = " ".join(text.split())
    if not text:
        raise ValueError("Пустое сообщение")
    if len(text) > MAX_LEN:
        raise ValueError("Больше 5 000 символов")
    return text


def predict(model, texts):
    data = [clean(t) for t in texts]
    for i in range(0, len(data), 128):
        for row in model.predict_proba(data[i:i+128]):
            yield dict(zip(model.classes_.tolist(), row.tolist()))


def read_csv(name, content):
    if not name.lower().endswith(".csv"):
        raise ValueError("Выберите файл с расширением .csv.")
    if not content or len(content) > 5 * 1024**2:
        raise ValueError("Нужен непустой CSV размером до 5 МБ.")
    if b"\x00" in content or content.startswith(b"PK\x03\x04"):
        raise ValueError("Сохраните таблицу в формате CSV UTF-8.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = content.decode("cp1251")
        except UnicodeDecodeError:
            raise ValueError("Сохраните файл в UTF-8 или Windows-1251.") from None
    try:
        for delimiter in (",", ";", "\t"):
            reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
            try:
                head = [s.strip().lower() for s in next(reader, [])]
            except csv.Error:
                continue
            if "text" in head:
                break
        else:
            raise ValueError("Не найден столбец text. Проверьте первую строку и разделитель.")
        if head.count("text") != 1:
            raise ValueError("Оставьте один столбец text.")
        idx = head.index("text")
        rows = []
        for n, row in enumerate(reader, 1):
            if n > MAX_ROWS:
                raise ValueError("Разделите файл на части по 10 000 записей.")
            if row and len(row) != len(head):
                raise ValueError(f"Запись {n}: число полей отличается от заголовка. Проверьте кавычки и разделитель.")
            rows.append(row[idx] if row else "")
    except csv.Error:
        raise ValueError("Неверная структура CSV. Проверьте кавычки и длину полей.") from None
    if not rows:
        raise ValueError("В файле есть заголовок, но нет сообщений.")
    return rows


def classify_rows(model, rows):
    items, valid, indices = [], [], []
    for i, raw in enumerate(rows):
        item = {"№": i+1, "Текст": raw, "Класс": "", "Вероятность, %": None,
                "Метка": "", "Ошибка": "", **{"p_"+c: None for c in NAMES}}
        items.append(item)
        try:
            valid.append(clean(raw))
            indices.append(i)
        except ValueError as exc:
            item["Ошибка"] = str(exc)
    for i, probs in zip(indices, predict(model, valid), strict=True):
        label = max(probs, key=probs.get)
        items[i].update({"Класс": NAMES[label], "Вероятность, %": round(100*probs[label], 2),
                         "Метка": label, **{"p_"+c: p for c, p in probs.items()}})
    return pd.DataFrame(items)


def export_csv(frame):
    # Защита от выполнения формул при открытии CSV в таблицах.
    result = frame.copy()
    result["Текст"] = result["Текст"].map(
        lambda s: "'" + s if s.lstrip().startswith(("=", "+", "-", "@")) or s.startswith(("\t","\r","\n")) else s)
    return result.to_csv(index=False, sep=";", decimal=",", quoting=csv.QUOTE_ALL).encode("utf-8-sig")

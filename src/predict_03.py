"""Прогноз сохранённой модели из задания 03."""
from pathlib import Path
import sys
import unicodedata
import joblib

folder = Path(__file__).resolve().parents[1]
base = folder.parent if folder.name == "notebooks" else folder
path = next((p for p in (base / "models" / "baseline.joblib", folder / "baseline.joblib")
             if p.is_file()), None)
if path is None:
    raise FileNotFoundError("Поместите baseline.joblib в папку models или рядом с ноутбуком.")

model = joblib.load(path)

def predict(text):
    if not isinstance(text, str):
        raise TypeError("Вход должен быть строкой.")
    text = unicodedata.normalize("NFC", text)
    for symbol in ("\u200b", "\ufeff", "\x00"):
        text = text.replace(symbol, "")
    text = " ".join(text.split())
    if not text:
        raise ValueError("Введите непустое сообщение.")
    probs = model.predict_proba([text])[0]
    return model.classes_[probs.argmax()], dict(zip(model.classes_.tolist(), probs.tolist()))


if __name__ == "__main__":
    message = " ".join(sys.argv[1:]) if len(sys.argv)>1 else input("Введите текст: ")
    try:
        label, proba = predict(message)
    except ValueError as exc:
        sys.exit(str(exc))
    print("Прогноз:", label)
    for name, value in sorted(proba.items(), key=lambda pair: -pair[1]):
        print(f"{name:10} {value:.2%}")

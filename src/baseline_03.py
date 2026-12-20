"""Обучение и оценка модели из 03.ipynb. Запускайте как отдельный скрипт."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import platform
import sys
import joblib
import numpy as np
import pandas as pd
import sklearn
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from threadpoolctl import threadpool_limits

cwd = Path(__file__).resolve().parents[1]
root = cwd.parent if cwd.name == "notebooks" else cwd
labels = ["neutral", "positive", "negative", "speech", "skip"]
print("Python", platform.python_version(), " / scikit-learn", sklearn.__version__)

def read_split():
    names = ["train.csv", "val.csv"]
    for folder in (root / "data" / "processed", cwd, root):
        if all((folder / n).is_file() for n in names):
            return [pd.read_csv(folder / n, keep_default_na=False) for n in names]

    # Если локальных CSV нет, читаем их прямо из архива.
    archive = next((p for p in (cwd / "03_data.zip", root / "03_data.zip")
                    if p.is_file()), None)
    if archive is None:
        raise FileNotFoundError("Нужны train.csv и val.csv из задания 02 или архив 03_data.zip.")
    with ZipFile(archive) as z:
        if not set(names).issubset(z.namelist()):
            raise ValueError("В архиве нужны train.csv и val.csv. Выберите 03_data.zip.")
        return [pd.read_csv(z.open(n), keep_default_na=False) for n in names]

train, val = read_split()
for part in (train, val):
    assert {"text", "label", "group", "id", "source"} <= set(part.columns)
    assert part["id"].is_unique and part["text"].str.strip().ne("").all()
    assert set(part["label"]) == set(labels)

assert (len(train), len(val)) == (24794, 2755)
for field in ("id", "group", "text"):
    assert set(train[field]).isdisjoint(val[field]), f"Пересечение по {field}"

counts = pd.DataFrame({"train": train.label.value_counts(), "val": val.label.value_counts()})
counts = counts.loc[labels]
counts.loc["Всего"] = counts.sum()
print(counts.to_string())
print("\nОбщих идентификаторов, групп и очищенных текстов нет.")

X_train = train["text"]
y_train = train["label"]
X_val = val["text"]
y_val = val["label"]

baseline = Pipeline([
    ("tfidf", TfidfVectorizer(
        token_pattern=r"[а-яёa-z0-9_]+",
        ngram_range=(1, 1),
        min_df=2,
        sublinear_tf=True,
        norm="l2"
    )),
    ("classifier", LogisticRegression(
        C=4.0, solver="lbfgs", max_iter=400, tol=1e-5, random_state=42
    ))
])

with threadpool_limits(limits=1):
    baseline.fit(X_train, y_train)

n_features = len(baseline["tfidf"].vocabulary_)
print("Сообщений для обучения:", len(X_train))
print("Слов в словаре:", n_features)
print("Число итераций:", baseline["classifier"].n_iter_.max())

probabilities = baseline.predict_proba(X_val)
classes = baseline.classes_
prediction = classes[probabilities.argmax(axis=1)]
assert probabilities.shape == (len(val), len(labels))
assert np.isfinite(probabilities).all()
assert np.allclose(probabilities.sum(axis=1), 1.0)
assert np.array_equal(prediction, baseline.predict(X_val))

answers = pd.DataFrame({"id": val["id"], "true": y_val, "prediction": prediction})
for i, label in enumerate(classes):
    answers["p_" + label] = probabilities[:, i]

assert answers["id"].equals(val["id"])
print("Размер таблицы вероятностей:", probabilities.shape)
print("Порядок классов:", classes.tolist())
print("Количество и порядок ответов совпадают с исходными строками.")

scores = {
    "Macro-F1": f1_score(y_val, prediction, average="macro"),
    "Weighted F1": f1_score(y_val, prediction, average="weighted"),
    "Accuracy": accuracy_score(y_val, prediction)
}
correct = int((prediction == y_val).sum())
for name, value in scores.items():
    print(f"{name:<12} {value:.4f}")
print(f"Верно: {correct} из {len(val)}. Ошибок: {len(val) - correct}.\n")
report = classification_report(y_val, prediction, labels=labels, output_dict=True, zero_division=0)
print(classification_report(y_val, prediction, labels=labels, digits=4, zero_division=0))

matrix = confusion_matrix(y_val, prediction, labels=labels)
assert matrix.trace() == correct and matrix.sum() == len(val)
fig, ax = plt.subplots(figsize=(7.1, 4.5))
ax.imshow(matrix, cmap="Blues", vmin=0, aspect="auto")
ax.set_xticks(range(len(labels)), labels)
ax.set_yticks(range(len(labels)), labels)
ax.set_xlabel("Прогноз модели", labelpad=9)
ax.set_ylabel("Метка корпуса", labelpad=9)
ax.set_title("Базовая модель на валидационной выборке", pad=14)
for (row, col), count in np.ndenumerate(matrix):
    ax.text(col, row, str(count), ha="center", va="center", fontsize=12,
            color="white" if count > 0.53 * matrix.max() else "#102f48",
            fontweight="bold" if row == col else "normal")
ax.tick_params(length=0)
fig.tight_layout()
reports = root / "reports"
reports.mkdir(exist_ok=True)
fig.savefig(reports / "03_confusion.png", dpi=180, bbox_inches="tight")
plt.close(fig)

example_ids = [
    "random_posts-6918", "random_posts-4594", "random_posts-14130",
    "random_posts-17058", "random_posts-3093", "random_posts-993"
]
examples = answers[["id", "true", "prediction"]].copy()
examples["text"] = val["text"]
examples["probability"] = probabilities.max(axis=1)
examples = examples.set_index("id").loc[example_ids].reset_index()

for row in examples.itertuples():
    mark = "Верно" if row.true == row.prediction else "Ошибка"
    print(f"{mark} ({row.id})  «{row.text}»")
    print(f"Метка: {row.true}. Прогноз: {row.prediction} ({row.probability:.2%}).\n")

tfidf = baseline["tfidf"]
features = tfidf.transform(X_val)
empty = features.getnnz(axis=1) == 0
i = int(np.flatnonzero(val["id"] == "random_posts-17058")[0])
print("Текст:", X_val.iloc[i])
print("Токены:", tfidf.build_analyzer()(X_val.iloc[i]))
print("Слова из словаря:", tfidf.inverse_transform(features[i])[0].tolist())
print("Сообщений без известных слов:", int(empty.sum()))
print("Прогнозы для них:", answers.loc[empty, "prediction"].value_counts().to_dict())
print("Из них классифицировано верно:", int((prediction[empty] == y_val.to_numpy()[empty]).sum()))

models = root / "models"
models.mkdir(exist_ok=True)
model_file = models / "baseline.joblib"
joblib.dump(baseline, model_file, compress=3)
answers.to_csv(reports / "03_predictions.csv", index=False, encoding="utf-8-sig")
examples.to_csv(reports / "03_examples.csv", index=False, encoding="utf-8-sig")

config = {
    "data": {"train": len(train), "validation": len(val), "features": n_features},
    "tfidf": {k: tfidf.get_params()[k] for k in (
        "analyzer", "token_pattern", "ngram_range", "min_df", "lowercase",
        "sublinear_tf", "use_idf", "smooth_idf", "norm"
    )},
    "logistic_regression": {k: baseline["classifier"].get_params()[k] for k in (
        "C", "solver", "max_iter", "tol", "random_state", "class_weight"
    )},
    "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                 "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__}
}
metrics = {"validation": scores, "correct": correct, "errors": len(val) - correct,
           "classes": labels, "matrix": matrix.tolist(), "report": report}
for name, obj in [("03_metrics", metrics), ("03_config", config)]:
    (reports / (name + ".json")).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8"
    )

loaded = joblib.load(model_file)
assert np.array_equal(loaded.predict(X_val), prediction)
np.testing.assert_allclose(loaded.predict_proba(X_val), probabilities, atol=1e-12, rtol=0)
print(f"После загрузки совпали все {len(val)} ответов. Разница вероятностей не превышает 1e-12.")

with ZipFile(root / "03_results.zip", "w", ZIP_DEFLATED) as z:
    z.write(model_file, "models/baseline.joblib")
    for filename in ["03_metrics.json", "03_config.json", "03_predictions.csv",
                     "03_examples.csv", "03_confusion.png"]:
        z.write(reports / filename, "reports/" + filename)
print("Модель и отчёты сохранены в 03_results.zip.")

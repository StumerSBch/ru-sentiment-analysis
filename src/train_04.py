from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import sys
import gc
import platform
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

root = Path(__file__).resolve().parents[1]
reports, models = root / "reports", root / "models"
for folder in (reports, models):
    folder.mkdir(exist_ok=True)
labels = ["neutral", "positive", "negative", "speech", "skip"]
print("Python", platform.python_version(), " / scikit-learn", sklearn.__version__)
# %%
def load_data():
    names = ["train.csv", "val.csv"]
    for folder in (root / "data" / "processed", Path.cwd(), root):
        if all((folder / f).is_file() for f in names):
            return [pd.read_csv(folder / f, keep_default_na=False) for f in names]
    archive = next((p / "03_data.zip" for p in (root, Path.cwd())
                    if (p / "03_data.zip").is_file()), None)
    if archive is None and "google.colab" in sys.modules:
        from google.colab import files
        print("Выберите 03_data.zip целиком.")
        uploaded = files.upload()
        archive = next((Path(p) for p in uploaded if p.lower().endswith(".zip")), None)
    if archive is None:
        raise FileNotFoundError("Нужен 03_data.zip из задания 03.")
    with ZipFile(archive) as z:
        return [pd.read_csv(z.open(f), keep_default_na=False) for f in names]

train, val = load_data()
assert (len(train), len(val)) == (24794, 2755)
for key in ["id", "group", "text"]:
    assert set(train[key]).isdisjoint(val[key])
assert train.id.is_unique and val.id.is_unique
assert set(train.label) == set(val.label) == set(labels)
x, y = val.text, val.label
print("Обучение", len(train), "  Валидация", len(val))
# %%
variants = {
    "03": {},
    "word": {"ngram_range": (1, 2)},
    "char": {"analyzer": "char_wb", "ngram_range": (3, 5)},
    "balanced": {"class_weight": "balanced"}
}
def fit_model(name):
    params = variants[name].copy()
    weight = params.pop("class_weight", None)
    if name != "char":
        params["token_pattern"] = r"[а-яёa-z0-9_]+"
    model = Pipeline([
        ("tfidf", TfidfVectorizer(min_df=2, sublinear_tf=True, norm="l2", **params)),
        ("classifier", LogisticRegression(C=4, solver="lbfgs", max_iter=400,
                                          tol=1e-5, random_state=42, class_weight=weight))
    ])
    with threadpool_limits(limits=1):
        model.fit(train.text, train.label)
    return model

scores, details, matrices = {}, {}, {}
answers = pd.DataFrame({"id": val.id, "true": y})
def evaluate(name, model):
    pred = model.predict(x)
    answers[name] = pred
    scores[name] = {
        "Macro-F1": f1_score(y, pred, average="macro"),
        "Weighted F1": f1_score(y, pred, average="weighted"),
        "Accuracy": accuracy_score(y, pred),
        "correct": int((pred == y).sum()),
        "features": len(model["tfidf"].vocabulary_),
        "iterations": int(model["classifier"].n_iter_.max())
    }
    details[name] = classification_report(y, pred, labels=labels, output_dict=True, zero_division=0)
    matrices[name] = confusion_matrix(y, pred, labels=labels).tolist()
    print(name, scores[name], flush=True)

baseline_path = models / "baseline.joblib"
if baseline_path.exists() and sklearn.__version__ == "1.8.0":
    baseline = joblib.load(baseline_path)
else:
    baseline = fit_model("03")
evaluate("03", baseline)
print(pd.DataFrame(matrices["03"], index=labels, columns=labels))
empty = baseline["tfidf"].transform(x).getnnz(axis=1) == 0
print("Без известных слов", int(empty.sum()), "из них ошибок", int((empty & (answers["03"] != y)).sum()))
del baseline
# %%
best = "03"
def experiment(name, leader):
    model = fit_model(name)
    evaluate(name, model)
    if scores[name]["Macro-F1"] > scores[leader]["Macro-F1"]:
        joblib.dump(model, models / "best_04.joblib", compress=3)
        return name
    return leader

best = experiment("word", best)
gc.collect()
# %%
best = experiment("char", best)
gc.collect()
# %%
best = experiment("balanced", best)
if best == "03":
    joblib.dump(fit_model("03"), models / "best_04.joblib", compress=3)
# %%
table = pd.DataFrame.from_dict(scores, orient="index")
table["delta_macro"] = table["Macro-F1"] - table.loc["03", "Macro-F1"]
by_class = pd.DataFrame({k: [r[c]["f1-score"] for c in labels] for k, r in details.items()}, index=labels)
assert best == table["Macro-F1"].idxmax()
print(table.round(5).to_string())
print("\nF1 по классам")
print(by_class.round(4).to_string())
print("\nВыбран вариант", best)
table.to_csv(reports / "04_experiments.csv", index_label="variant")
by_class.to_csv(reports / "04_class_f1.csv", index_label="label")
# %%
names = ["База 03", "Слова 1–2", "Символы 3–5", "Веса классов"]
fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
colors = ["#137866" if k == best else "#4b6c90" for k in table.index]
bars = ax.barh(names, table["Macro-F1"], color=colors, height=.62)
ax.bar_label(bars, fmt="%.4f", padding=5)
ax.invert_yaxis()
ax.set_xlim(0, 0.8)
ax.set_xlabel("Macro-F1 на валидационной выборке")
ax.spines[["right", "top"]].set_visible(False)
fig.savefig(reports / "04_scores.png", dpi=150)
plt.show()
plt.close(fig)
# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
limit = max(np.max(matrices[k]) for k in ("03", best))
for ax, key, title in zip(axes, ["03", best], ["Базовая модель", "Лучший вариант · " + best]):
    arr = np.array(matrices[key])
    ax.imshow(arr, cmap="Blues", vmin=0, vmax=limit)
    ax.set_xticks(range(5), labels, rotation=25)
    ax.set_yticks(range(5), labels)
    ax.set(title=title, xlabel="Прогноз", ylabel="Метка корпуса")
    for (i, j), n in np.ndenumerate(arr):
        ax.text(j, i, str(n), ha="center", va="center",
                color="white" if n > limit / 2 else "#172b43")
fig.savefig(reports / "04_matrices.png", dpi=150)
plt.show()
plt.close(fig)
# %%
was_right = answers["03"] == y
now_right = answers[best] == y
fixed = ~was_right & now_right
lost = was_right & ~now_right
assert fixed.sum() - lost.sum() == now_right.sum() - was_right.sum()
print("Исправлено", int(fixed.sum()), "  Новых ошибок", int(lost.sum()))
print("Ошибок обеих моделей", int((~was_right & ~now_right).sum()))
print("Верно на 90 текстах без слов из исходного словаря", int((empty & now_right).sum()))
examples = answers.copy()
examples["text"] = x
samples = []
for title, mask in [("Исправлено", fixed), ("Новая ошибка", lost), ("Осталась ошибка", ~was_right & ~now_right)]:
    group = examples.loc[mask & x.str.len().between(10, 55) & ~x.str.contains(r"\d")].copy()
    group = group.drop_duplicates("true").head(3)
    group["result"] = title
    samples.append(group)
    print("\n" + title)
    print(group[["id", "text", "true", "03", best]].to_string(index=False))
pd.concat(samples).to_csv(reports / "04_examples.csv", index=False, encoding="utf-8-sig")
# %%
model = joblib.load(models / "best_04.joblib")
assert np.array_equal(model.predict(x), answers[best])
prob = model.predict_proba(x)
np.testing.assert_allclose(prob.sum(axis=1), 1.0)
for i, c in enumerate(model.classes_):
    answers["p_" + c] = prob[:, i]
answers.to_csv(reports / "04_predictions.csv", index=False, encoding="utf-8-sig")
info = dict(best=best, labels=labels, scores=scores, reports=details, matrices=matrices,
            fixed=int(fixed.sum()), lost=int(lost.sum()))
config = dict(variants=variants, train=len(train), val=len(val),
              python=platform.python_version(), sklearn=sklearn.__version__,
              tfidf=model["tfidf"].get_params(), classifier=model["classifier"].get_params())
for filename, data in [("04_metrics", info), ("04_config", config)]:
    (reports / (filename + ".json")).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
with ZipFile(root / "04_results.zip", "w", ZIP_DEFLATED) as z:
    z.write(models / "best_04.joblib", "models/best_04.joblib")
    for name in ["experiments.csv", "class_f1.csv", "scores.png", "matrices.png",
                 "examples.csv", "predictions.csv", "metrics.json", "config.json"]:
        z.write(reports / ("04_" + name), "reports/04_" + name)
print("Все прогнозы совпали после загрузки. Результаты сохранены в 04_results.zip.")

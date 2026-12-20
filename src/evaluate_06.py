from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
from time import perf_counter_ns
import io, json, os, platform, sys, unicodedata
import joblib, sklearn, psutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

root = Path(__file__).resolve().parents[1]
reports = root / "reports"
reports.mkdir(exist_ok=True)
labels = ["neutral", "positive", "negative", "speech", "skip"]
if sklearn.__version__ != "1.6.1":
    raise RuntimeError("Установите scikit-learn==1.6.1 и перезапустите среду.")
print("Python", platform.python_version(), "scikit-learn", sklearn.__version__)
# %%
def inputs():
    archive = next((p / "06_data.zip" for p in (root, Path.cwd())
                    if (p / "06_data.zip").is_file()), None)
    if archive is None and "google.colab" in sys.modules:
        from google.colab import files
        print("Выберите архив 06_data.zip")
        uploaded = files.upload()
        archive = next((Path(p) for p in uploaded if p.lower().endswith(".zip")), None)
    names = ["test.csv", "best_04.joblib", "06_validation.json"]
    if archive:
        with ZipFile(archive) as z:
            return [z.read(n) for n in names]
    return [(folder/n).read_bytes() for folder,n in zip(
        (root/"data/processed", root/"models", reports), names)]

raw, binary, reference = inputs()
expected = ["4ca9ca6f7358065f60238f30e4754d7606f3ad061531e4a05ee675897d370867",
            "94a28b8187950d0e83bb0511f5c9ca8e36f6e3628a9da684e8ec240b7d4ba356",
            "400e28ac97eca6642283c0ae8f89c56ac152587f7f256e5785dcd8be563d491e"]
for buf, digest in zip([raw, binary, reference], expected):
    if sha256(buf).hexdigest() != digest:
        raise ValueError("Файлы отличаются от контрольных. Используйте исходный 06_data.zip.")
test = pd.read_csv(io.BytesIO(raw), keep_default_na=False)
model = joblib.load(io.BytesIO(binary))
val = json.loads(reference)
assert test.id.tolist() == [f"test-{n}" for n in range(1,2968)]
assert test.source.eq("test").all() and test.text.str.strip().ne("").all()
assert set(test.label) == set(model.classes_) == set(labels)
print("Модель", model["tfidf"].analyzer, model["tfidf"].ngram_range,
      type(model["classifier"]).__name__)
print(test.label.value_counts().reindex(labels).to_string())
print("Всего", len(test))
# %%
probs = model.predict_proba(test.text)
pred = model.classes_[probs.argmax(axis=1)]
assert probs.shape == (2967,5) and np.allclose(probs.sum(axis=1), 1)
y = test.label
matrix = confusion_matrix(y, pred, labels=labels)
report = classification_report(y, pred, labels=labels, output_dict=True, zero_division=0)
per_class = pd.DataFrame([report[k] for k in labels], index=labels)
per_class["support"] = per_class.support.astype(int)
metrics = {"Macro-F1":report["macro avg"]["f1-score"],
           "Weighted F1":report["weighted avg"]["f1-score"], "Accuracy":report["accuracy"]}
correct = int(matrix.trace())
scores = pd.DataFrame({"val":{k:val["scores"][k] for k in metrics},"test":metrics})
scores["test − val"] = scores.test - scores.val
print(scores.to_string(float_format=lambda n:f"{n:.6f}"))
print("Верно",correct,"из",len(y),"  Ошибок",len(y)-correct)
print(per_class.round(4).to_string())
answers = pd.DataFrame({"id":test.id, "true":y, "prediction":pred})
for j,k in enumerate(model.classes_):
    answers["p_"+k] = probs[:,j]
answers.to_csv(reports/"06_predictions.csv",index=False)
scores.to_csv(reports/"06_comparison.csv",index_label="metric")
per_class.to_csv(reports/"06_classes.csv",index_label="class")
print(pd.DataFrame(matrix,index=labels,columns=labels).to_string())
# %%
fig, ax = plt.subplots(figsize=(8, 5.3), layout="constrained")
ax.imshow(matrix, cmap="Blues", vmin=0)
ax.set_xticks(range(5), labels)
ax.set_yticks(range(5), labels)
ax.set(title="Тест RuSentiment · 2 967 сообщений", xlabel="Прогноз модели", ylabel="Метка корпуса")
for (i,j), n in np.ndenumerate(matrix):
    ax.text(j, i, f"{n}\n{n / matrix[i].sum():.1%}", ha="center", va="center",
            color="white" if n > matrix.max()*.5 else "#162e44")
fig.savefig(reports/"06_matrix.png",dpi=140)
plt.show(block=False)
plt.close(fig)
# %%
comparison = pd.DataFrame({"val":[val["reports"][k]["f1-score"] for k in labels],
                           "test":per_class["f1-score"]},index=labels)
comparison["val_share"] = [val["reports"][k]["support"]/2755 for k in labels]
comparison["test_share"] = per_class.support/len(test)
print(comparison.round(4).to_string())
print("Weighted F1 теста с долями val", round(float(comparison.test @ comparison.val_share),4))
comparison.to_csv(reports/"06_by_split.csv",index_label="class")
fig, axes = plt.subplots(1,2,figsize=(11,4.7),layout="constrained")
for ax, data, title in zip(axes, [scores,comparison], ["Общие метрики", "F1 по классам"]):
    pos = np.arange(len(data))
    for offset, key, name, color in [(-.18,"val","Валидация","#486598"),(.18,"test","Тест","#11816d")]:
        bars = ax.barh(pos+offset, data[key], height=.34, color=color, label=name)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax.set_yticks(pos,data.index)
    ax.invert_yaxis()
    ax.set_xlim(0,1.08)
    ax.spines[["top","right"]].set_visible(False)
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.10),ncol=2,frameon=False)
fig.savefig(reports/"06_comparison.png",dpi=140)
plt.show(block=False)
plt.close(fig)
# %%
cases = [
    ("positive", "Какие же вкусные пироги, я в восторге!"),
    ("negative", "Ужасный сервис, заказ так и не привезли."),
    ("neutral", "В среду библиотека откроется в десять часов."),
    ("speech", "Поздравляю с окончанием семестра!"),
    ("skip", "хззз ... /// ааыыы %% 77"),
    ("negative", "Прекрасно, опять сломали мой заказ. Просто супер!"),
    ("positive", "Не ожидал, что доставка окажется такой быстрой. Очень доволен!"),
    ("negative", "Спасибо, что оставили нас без отопления на выходные."),
    ("neutral", "Курьер оставил посылку у двери в 16 часов."),
    ("negative", "Заказ жду уже третью неделю, поддержки как не было, так и нет.")
]
examples = pd.DataFrame(cases, columns=["expected","text"])
s = model.predict_proba(examples.text)
examples["prediction"] = model.classes_[s.argmax(axis=1)]
examples["probability"] = s.max(axis=1)
examples["match"] = examples.expected == examples.prediction
examples.to_csv(reports/"06_examples.csv",index=False, encoding="utf-8-sig")
for row in examples.itertuples():
    print(row.text, "\n ", row.expected, "→", row.prediction, f"{row.probability:.2%}")
# %%
def environment():
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":",1)[1].strip()
                break
    return dict(os=platform.platform(), cpu=cpu, logical_cpu=os.cpu_count(),
                visible_ram_GiB=round(psutil.virtual_memory().total/2**30,2),
                python=platform.python_version(), sklearn=sklearn.__version__,
                numpy=np.__version__, pandas=pd.__version__,joblib=joblib.__version__)
env = environment()
for key,value in env.items():
    print(key, value)
# %%
from src.sentiment_05 import predict

texts = test.text.tolist()
def run_batch(batch):
    return [max(row, key=row.get) for row in predict(model, batch)]

assert run_batch(texts) == pred.tolist()
timings = []
def measure(name, batch, repeats):
    run_batch(batch)
    for i in range(repeats):
        start = perf_counter_ns()
        run_batch(batch)
        elapsed = (perf_counter_ns()-start)/1e6
        timings.append([name,len(batch),i+1,elapsed])

measure("Один текст", [cases[0][1]], 101)
measure("100 текстов", texts[:100], 21)
measure("Весь тест", texts, 7)
raw_time = pd.DataFrame(timings, columns=["mode","size","run","ms"])
raw_time.to_csv(reports/"06_runs.csv", index=False)
speed = raw_time.groupby("mode",sort=False).agg(
    size=("size","first"), runs=("ms","size"), median_ms=("ms","median"),
    p95_ms=("ms", lambda x: x.quantile(.95)))
speed["ms_per_text"] = speed.median_ms/speed["size"]
speed["texts_per_sec"] = 1000/speed.ms_per_text
print(speed.round(4).to_string())
speed.to_csv(reports/"06_speed.csv")
# %%
summary = dict(environment=env, hashes=expected, labels=labels, validation=val["scores"],
               test=metrics, correct=correct, errors=len(test)-correct, report=report,
               matrix=matrix.tolist(),speed=speed.to_dict(orient="index"))
(reports/"06_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),encoding="utf-8")
with ZipFile(root/"06_results.zip","w",ZIP_DEFLATED) as z:
    for name in ["validation.json","metrics.json","predictions.csv","comparison.csv","classes.csv",
                 "matrix.png","comparison.png","by_split.csv","examples.csv","runs.csv","speed.csv"]:
        z.write(reports/("06_"+name),"reports/06_"+name)
print("Результаты сохранены в 06_results.zip.")

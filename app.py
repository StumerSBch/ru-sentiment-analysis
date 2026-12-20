"""Интерфейс задания 05. Запуск из корня проекта через streamlit run app.py."""
from pathlib import Path
import streamlit as st
from src.sentiment_05 import NAMES, MAX_LEN, load_model, predict, read_csv, classify_rows, export_csv

st.set_page_config(page_title="Тональность · RuSentiment", page_icon="💬", layout="wide")
st.html(Path(__file__).with_name("style_05.css"))
colors = dict(positive="#10866e", neutral="#536aa2", negative="#d34556",
              speech="#7550c8", skip="#987124")
hints = dict(positive="Радость, одобрение или похвала", neutral="Факты без явной оценки",
             negative="Недовольство, грусть или критика", speech="Приветствие, благодарность или поздравление",
             skip="Шум, цитата или неоднозначный фрагмент")


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


def chart(probs):
    top = max(probs, key=probs.get)
    bars = ""
    for key in sorted(probs, key=probs.get, reverse=True):
        pct = probs[key]*100
        value = f"{pct:.2f}".replace(".", ",")
        bars += f"""<div class="bar"><span>{NAMES[key]}</span>
        <div class="track"><div style="width:{pct}%;background:{colors[key]}"></div></div>
        <span>{value} %</span></div>"""
    st.html(f"""<div class="eyebrow">РЕЗУЛЬТАТ</div>
    <div class="answer" style="color:{colors[top]}">{NAMES[top]} <small>{top}</small></div>
    {bars}<div class="note">Вероятности отражают оценку модели для этого текста.</div>""")


def single():
    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True):
        st.html('<div class="eyebrow">СООБЩЕНИЕ</div>')
        message = st.text_area("Текст сообщения", label_visibility="collapsed",
                               placeholder="Напишите сообщение или вставьте отзыв…",
                               key="message", height=148, max_chars=MAX_LEN)
        if st.button("Определить тональность", type="primary", width="stretch"):
            st.session_state.pop("last", None)
            try:
                st.session_state.last = (message, next(predict(model, [message])))
            except ValueError as exc:
                st.warning(f"{exc}. Введите текст для анализа.")
            except Exception:
                st.error("Не удалось обработать сообщение. Проверьте модель и зависимости.")
    with right, st.container(border=True):
        result = st.session_state.get("last")
        if result and result[0] == message:
            chart(result[1])
        else:
            st.html('<div class="eyebrow">РЕЗУЛЬТАТ</div><div class="blank">Здесь появятся класс сообщения и диаграмма вероятностей.</div>')


def batch():
    with st.container(border=True):
        st.html('<div class="eyebrow">ЗАГРУЗКА CSV</div>')
        st.write("Добавьте столбец **text**. Подойдут UTF-8 и Windows-1251. До 10 000 строк и 5 МБ.")
        f = st.file_uploader("Загрузите файл CSV", label_visibility="collapsed", key="file05",
                             on_change=lambda: st.session_state.pop("table05", None))
        a, b = st.columns(2)
        run = a.button("Обработать CSV", type="primary", disabled=f is None, width="stretch")
        b.download_button("Скачать пример CSV", Path(__file__).with_name("examples").joinpath("messages.csv").read_bytes(),
                          "messages.csv", "text/csv", width="stretch", on_click="ignore")
        if run:
            st.session_state.pop("table05", None)
            try:
                with st.spinner("Обработка сообщений…"):
                    st.session_state.table05 = classify_rows(model, read_csv(f.name, f.getvalue()))
            except ValueError as exc:
                st.error(str(exc))
            except Exception:
                st.error("Не удалось обработать файл. Проверьте CSV и окружение приложения.")
    if f is not None and "table05" in st.session_state:
        frame = st.session_state.table05
        bad = int(frame["Ошибка"].ne("").sum())
        with st.container(border=True):
            st.markdown(f"**Всего записей — {len(frame)} · Обработано — {len(frame)-bad} · Пропущено — {bad}**")
            cols = ["№", "Текст", "Класс", "Вероятность, %"] + (["Ошибка"] if bad else [])
            st.dataframe(frame[cols], hide_index=True, width="stretch", height=min(350, 38+35*len(frame)),
                         column_config={"Текст": st.column_config.TextColumn(width="large")})
            st.download_button("Скачать результаты CSV", export_csv(frame), "sentiment.csv",
                               "text/csv", type="primary", on_click="ignore")


st.html("""<div class="brand"><div class="mark"><i></i><i></i><i></i><i></i><i></i></div>
RuSentiment <span class="local">● &nbsp; Локальный режим</span></div>
<div class="title">Анализ тональности</div>
<div class="sub">Определите, какую оценку или эмоцию передаёт сообщение на русском языке.</div>""")
try:
    model = get_model()
except FileNotFoundError:
    st.error("Не найден файл models/best_04.joblib. Распакуйте архив полностью.")
    st.stop()
except Exception:
    st.error("Не удалось загрузить модель. Проверьте файл из архива и версии из requirements-05.txt.")
    st.stop()
mode = st.radio("Режим анализа", ["Одно сообщение", "Файл CSV"], horizontal=True, label_visibility="collapsed")
if mode == "Одно сообщение":
    single()
else:
    batch()
legend = "".join(f'<div><b style="color:{colors[k]}">● &nbsp;{v}</b><p>{hints[k]}</p></div>' for k,v in NAMES.items())
st.html(f'<div class="legendTitle">Что означают классы</div><div class="legend">{legend}</div>')

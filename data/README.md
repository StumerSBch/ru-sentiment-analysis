# RuSentiment · данные для задания 02

[Статья Rogers et al. (2018)](https://aclanthology.org/C18-1064/) · [Архив с CSV](https://github.com/strawberrypie/rusentiment/tree/7f2afa11a9483f5251cd5156ac848d098b502be0/Dataset) · [Инструкция разметчикам](https://github.com/text-machine-lab/rusentiment)

Архивная копия указывает лицензию CC BY-NC-SA 4.0. Работа предназначена для учебного некоммерческого использования. Исходные и обработанные сообщения в Git не добавляются.

## Запуск из корня проекта
Распакуйте папки рядом с основным README. Для подготовки CSV достаточно Python 3.10+ без сторонних пакетов.

```bash
python src/data.py
```

Скрипт скачивает отсутствующие файлы и сверяет SHA-256. При отсутствии доступа к raw.githubusercontent.com скачайте архив репозитория по ссылке выше через Code → Download ZIP. Перенесите из Dataset в data/raw/ три файла без пересохранения в Excel.

- rusentiment_random_posts.csv
- rusentiment_preselected_posts.csv
- rusentiment_test.csv

Для повторения исследования выполните команды ниже и выберите Run All. В ноутбуке уже сохранены результаты. Его можно запускать отдельно, в том числе в Colab.

```bash
python -m pip install -r requirements-02.txt
python -m jupyter lab notebooks/02_RuSentiment.ipynb
```

В data/processed/ появятся train.csv, val.csv, test.csv и сводка audit.json. При повторном запуске эти результаты перезаписываются. Поля CSV — id (файл и номер записи с единицы), text (очищенный текст), label (целевая метка), source (часть корпуса), group (номер компоненты сходства). На вход модели подавайте только text.

Описание разбиения находится в [отчёте](../reports/02_split.md).

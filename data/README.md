# RuSentiment · данные для задания 02

[Статья Rogers et al. (2018)](https://aclanthology.org/C18-1064/) · [Архив с CSV](https://github.com/strawberrypie/rusentiment/tree/7f2afa11a9483f5251cd5156ac848d098b502be0/Dataset) · [Инструкция разметчикам](https://github.com/text-machine-lab/rusentiment)

Архивная копия указывает лицензию CC BY-NC-SA 4.0. Работа предназначена для учебного некоммерческого использования. Полные выборки в Git не добавляются. В материалах заданий 03 и 04 приведены отдельные примеры.

## Запуск из корня проекта
Откройте терминал в папке с главным README. Для подготовки CSV достаточно Python 3.10+ без сторонних пакетов.

```bash
python src/data.py
```

Скрипт скачивает отсутствующие файлы и сверяет SHA-256. При отсутствии доступа к raw.githubusercontent.com скачайте архив репозитория по ссылке выше через Code → Download ZIP. Перенесите из Dataset в data/raw/ три файла без пересохранения в Excel.

- rusentiment_random_posts.csv
- rusentiment_preselected_posts.csv
- rusentiment_test.csv

Для повторения исследования выполните команды ниже и выберите Run All. В [notebook](../notebooks/02_RuSentiment.ipynb) уже сохранены результаты. Его также можно открыть в Colab.

```bash
python -m pip install -r requirements-02.txt
python -m jupyter lab notebooks/02_RuSentiment.ipynb
```

В data/processed/ появятся train.csv, val.csv, test.csv и сводка audit.json. При повторном запуске эти результаты перезаписываются. Поля CSV — id (файл и номер записи с единицы), text (очищенный текст), label (целевая метка), source (часть корпуса), group (номер компоненты сходства). На вход модели подавайте только text.

Для заданий 03 и 04 в Colab упакуйте только `train.csv` и `val.csv` из `data/processed/` в `03_data.zip` без вложенной папки. При локальном запуске скрипты читают эти файлы напрямую. Для задания 06 следуйте [отдельной инструкции](../README_06.md).

Описание разбиения находится в [отчёте](../reports/02_split.md).

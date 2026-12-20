"""Подготовка RuSentiment. Python 3.10+, стандартная библиотека."""
from pathlib import Path
from collections import Counter, defaultdict
from hashlib import sha256
from random import Random
from urllib.request import urlopen
import csv
import json
import re
import unicodedata

LABELS = ['neutral', 'positive', 'negative', 'speech', 'skip']
URL = 'https://raw.githubusercontent.com/strawberrypie/rusentiment/7f2afa11a9483f5251cd5156ac848d098b502be0/Dataset/'
FILES = {
    'random_posts': 'bfa850dd0548aaea682bcfa3f1106763c4ed1ed8f5341cec75fed61fda8ff2f3',
    'preselected_posts': 'f25f1a73dcb7be5d932cb65b931cf5ed2576c1c983df5fc98c1596ea48d28d88',
    'test': '35964a82c1ecf360e6d4a9fe31cf8532225213cf610ba13bb7eacb081446dc10'
}


def load(root):
    folder = root / 'data/raw'
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for source, digest in FILES.items():
        path = folder / f'rusentiment_{source}.csv'
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(URL + path.name, timeout=90) as response:
                data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f'Версия файла отличается от исследованной: {path}')
        if not path.exists():
            path.write_bytes(data)
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f, strict=True)
            if reader.fieldnames != ['label', 'text']:
                raise ValueError(path.name)
            for i, row in enumerate(reader, 1):
                if None in row or None in row.values():
                    raise ValueError((path.name, i))
                rows.append(dict(row, source=source, id=f'{source}-{i}'))
    return rows


def clean(text):
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'[\u200b\ufeff\x00]', '', text)
    return ' '.join(text.split())


def key(text):
    s = re.sub(r'https?://\S+|www\.\S+', ' URL ', text, flags=re.I)
    s = re.sub(r'\[(?:id|club)\d+\|[^\]]+\]|@[\w.]+', ' USER ', s, flags=re.I)
    s = s.casefold().replace('ё', 'е')
    return ' '.join(re.findall(r'\w+', s)) or s.strip()


def groups(rows):
    # Объединяем одинаковые ключи и близкие длинные посты в компоненты.
    keys = sorted({key(r['text']) for r in rows})
    parent = list(range(len(keys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def triples(s):
        w = s.split()
        return set(zip(w, w[1:], w[2:])) if len(w) >= 8 else set()

    sets = [triples(s) for s in keys]
    freq = Counter(t for ts in sets for t in ts)
    index = defaultdict(list)
    for i, ts in enumerate(sets):
        if not ts:
            continue
        # При Jaccard >= 0.85 пересечение содержит >= ceil(0.85 * |ts|)
        # триграмм. Достаточно искать по префиксу из редких триграмм.
        prefix = len(ts) - (85 * len(ts) + 99) // 100 + 1
        candidates = set()
        for t in sorted(ts, key=lambda x: (freq[x], x))[:prefix]:
            candidates.update(index[t])
        for j in candidates:
            if 100 * len(ts & sets[j]) >= 85 * len(ts | sets[j]):
                a, b = find(i), find(j)
                parent[max(a, b)] = min(a, b)
        for t in ts:
            index[t].append(i)
    return {s: find(i) for i, s in enumerate(keys)}


def prepare(rows):
    stats = Counter()
    valid = []
    for row in rows:
        text = clean(row['text'])
        if not text or row['label'] not in LABELS or '\ufffd' in text:
            if row['source'] == 'test':
                raise ValueError('Проверьте официальный тест')
            stats['invalid'] += 1
            continue
        valid.append(dict(row, text=text))
    mapping = groups(valid)
    for r in valid:
        r['group'] = mapping[key(r['text'])]
    test = [r for r in valid if r['source'] == 'test']
    held = {r['group'] for r in test}
    unique = defaultdict(list)
    for r in valid:
        if r['source'] == 'test':
            continue
        if r['group'] in held:
            stats['test_overlap'] += 1
        else:
            unique[r['text']].append(r)
    pool = defaultdict(list)
    for copies in unique.values():
        if len({r['label'] for r in copies}) > 1:
            stats['conflict'] += len(copies)
            continue
        stats['repeat'] += len(copies) - 1
        pool[copies[0]['group']].append(copies[0])

    # Цель — 10% каждого класса в валидации. Группа неделима.
    target = Counter(r['label'] for block in pool.values() for r in block)
    target = {c: round(n / 10) for c, n in target.items()}
    blocks = list(pool.values())
    Random(42).shuffle(blocks)
    blocks.sort(key=len, reverse=True)
    parts = {'train': [], 'val': [], 'test': test}
    for block in blocks:
        counts = Counter(r['label'] for r in block)
        gain = sum(abs(target[c]) - abs(target[c] - n) for c, n in counts.items())
        if gain > 0:
            parts['val'].extend(block)
            for c, n in counts.items():
                target[c] -= n
        else:
            parts['train'].extend(block)
    assert sum(map(len, parts.values())) + sum(stats.values()) == len(rows)
    assert len(test) == 2967
    seen = set()
    for part in parts.values():
        ids = {r['group'] for r in part}
        assert not ids & seen
        seen.update(ids)
        assert {r['label'] for r in part} == set(LABELS)
    return parts, stats


def save(root, parts, stats):
    folder = root / 'data/processed'
    folder.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        with (folder / f'{name}.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['id', 'text', 'label', 'source', 'group'])
            writer.writeheader()
            writer.writerows(part)
    audit = {name: Counter(r['label'] for r in part) for name, part in parts.items()}
    audit['excluded'] = stats
    (folder / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    save(root, *prepare(load(root)))

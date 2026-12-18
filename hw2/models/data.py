"""Чтение исходных словарей и воспроизводимое разбиение без меток времени."""

import csv
import gzip
import json
import tarfile
from array import array
from pathlib import Path
from shutil import copyfileobj

import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz

PARTS = ("history", "fit", "valid", "test")
FILES = ("user_ratings.gz", "item_meta.gz")


def unpack(archive, target):
    """Извлекаем только два именованных файла из архива."""
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            name = Path(member.name).name
            if member.isfile() and name in FILES:
                with stream.extractfile(member) as src, (target / name).open("wb") as dst:
                    copyfileobj(src, dst)
    if not all((target / name).is_file() for name in FILES):
        raise FileNotFoundError("Не все файлы извлечены из архива")
    return target


def rows(path):
    csv.field_size_limit(50_000_000)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as src:
        reader = csv.reader(src)
        next(reader)
        yield from reader


def parse(raw, codes):
    # Поля содержат только строковые числовые ключи и целочисленные значения.
    d = json.loads(raw.replace("'", '"'))
    idx = np.fromiter((codes.setdefault(k, len(codes)) for k in d), np.int32, count=len(d))
    rating = np.fromiter(d.values(), np.int8, count=len(d))
    if len(rating) and (rating.min() < 0 or rating.max() > 1):
        raise ValueError("Ожидались бинарные оценки")
    # 1 означает показ без положительной реакции, 2 — положительную реакцию.
    # Благодаря сдвигу можно отличить 0 в исходном словаре от отсутствующей оценки.
    return idx, rating + 1


def split_train(size, rng):
    permutation = rng.permutation(size)
    return np.split(permutation, [3 * size // 5, 4 * size // 5])


def prepare(source, cache, seed=42):
    source, cache = Path(source), Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    tag = cache / "prepared.json"
    signature = dict(seed=seed, sizes=[(source / name).stat().st_size for name in FILES], version=1)
    if tag.exists() and json.loads(tag.read_text()) == signature:
        return
    tag.unlink(missing_ok=True)
    codes, users = {}, []
    with (cache / "texts.jsonl").open("w", encoding="utf-8") as out:
        for _, item, title, body in rows(source / "item_meta.gz"):
            if item in codes:
                continue
            codes[item] = len(codes)
            out.write(json.dumps([title.strip(), body[:1500].strip()], ensure_ascii=False) + "\n")
    print("Статей с метаданными:", len(codes), flush=True)
    rng = np.random.default_rng(seed)
    buffers = [(array("i", [0]), array("i"), array("b")) for _ in PARTS]
    for _, user, train, test in rows(source / "user_ratings.gz"):
        users.append(int(user))
        ids, y = parse(train, codes)
        parts = [(ids[pos], y[pos]) for pos in split_train(len(ids), rng)]
        parts.append(parse(test, codes))  # отдельное, неизменённое хранилище
        for (indptr, indices, values), (idx, values_i) in zip(buffers, parts):
            indices.frombytes(idx.tobytes())
            values.frombytes(values_i.tobytes())
            indptr.append(len(indices))
        if len(users) % 20000 == 0:
            print("Прочитано пользователей:", len(users), flush=True)
    assert len(set(users)) == len(users)
    np.save(cache / "users.npy", np.array(users, dtype=np.int64))
    np.save(cache / "items.npy", np.array(list(codes), dtype=np.int64))
    for name, (ptr, idx, data) in zip(PARTS, buffers):
        part = csr_matrix(
            (
                np.frombuffer(data, np.int8),
                np.frombuffer(idx, np.int32),
                np.frombuffer(ptr, np.int32),
            ),
            shape=(len(users), len(codes)),
        )
        part.sort_indices()
        assert part.has_canonical_format
        save_npz(cache / f"{name}.npz", part, compressed=False)
    tag.write_text(json.dumps(signature))


def read_split(cache, name):
    return load_npz(Path(cache) / f"{name}.npz")


def texts(cache, n):
    with (Path(cache) / "texts.jsonl").open(encoding="utf-8") as src:
        records = [json.loads(row) for row in src]
    records.extend([["", ""]] * (n - len(records)))
    return tuple(map(list, zip(*records)))


def positives(ratings):
    result = ratings.copy()
    result.data -= 1
    result.eliminate_zeros()
    return result


def item_stats(ratings):
    positives_per_item = np.bincount(
        ratings.indices, weights=ratings.data - 1, minlength=ratings.shape[1]
    ).astype(np.int32)
    return np.bincount(ratings.indices, minlength=ratings.shape[1]), positives_per_item

"""Метрики с полным знаменателем, включая не найденные поиском цели."""

import numpy as np
import pandas as pd
from numba import njit
from .data import positives


def eligible(known, held):
    goals = positives(held)
    # Обе оценки в истории запрещают выдавать объект повторно.
    overlap = goals.multiply(known)
    overlap.data[:] = 1
    goals = (goals - overlap).tocsr()
    goals.eliminate_zeros()
    goals.sort_indices()
    counts = np.diff(goals.indptr)
    info = {
        "Пользователи": len(counts),
        "Исходных целей": goals.nnz + overlap.nnz,
        "Уже видимых целей": overlap.nnz,
        "Нет допустимых целей": (counts == 0).sum(),
        "Участвуют": (counts > 0).sum(),
        "Осталось целей": goals.nnz,
    }
    return goals, info


@njit(cache=True)
def metrics(ptr, idx, ids, n_items):
    k = ids.shape[1]
    weight = 1.0 / np.log2(np.arange(k) + 2.0)
    ideal = np.cumsum(weight)
    lookup = np.zeros(n_items, np.bool_)
    result = np.full((len(ids), 2), np.nan)
    for u in range(len(ids)):
        n = ptr[u + 1] - ptr[u]
        if n == 0:
            continue
        lookup[idx[ptr[u] : ptr[u + 1]]] = True
        dcg = 0.0
        hits = 0
        for p in range(k):
            j = ids[u, p]
            if j >= 0 and lookup[j]:
                dcg += weight[p]
                hits += 1
        lookup[idx[ptr[u] : ptr[u + 1]]] = False
        result[u, 0] = dcg / ideal[min(n, k) - 1]
        result[u, 1] = hits / n
    return result


def check_lists(ids, known):
    assert ids.shape[0] == known.shape[0]
    assert ids.min() >= -1 and ids.max() < known.shape[1]
    for start in range(0, len(ids), 4096):
        sl = ids[start : start + 4096]
        ordered = np.sort(sl, axis=1)
        assert not ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()
        u, t = np.nonzero(sl >= 0)
        if len(u):
            assert not np.asarray(known[u + start, sl[u, t]]).any()


def evaluate(known, held, output, cfg):
    predictions, pools, sizes = output
    goals, info = eligible(known, held)
    active = np.diff(goals.indptr) > 0
    info["Без опор среди участников"] = int((np.diff(positives(known).indptr)[active] == 0).sum())
    scores, rows, retrieval = {}, [], []
    for name, ids in predictions.items():
        check_lists(ids, known)
        score = metrics(goals.indptr, goals.indices, ids, known.shape[1])[active]
        scores[name] = score
        rows.append([name, *score.mean(axis=0), int(((ids[active] >= 0).sum(1) < cfg.K).sum())])
    for name, candidates, size in zip(["До фильтра", "После фильтра"], pools, sizes):
        check_lists(candidates, known)
        data = metrics(goals.indptr, goals.indices, candidates, known.shape[1])[active, 1]
        retrieval.append(
            [
                name,
                size[active].mean(),
                np.minimum(size[active], cfg.M).mean(),
                (size[active] == 0).sum(),
                data.mean(),
            ]
        )
    table = pd.DataFrame(
        rows, columns=["Метод", f"NDCG@{cfg.K}", f"Recall@{cfg.K}", "Неполных списков"]
    )
    recall = pd.DataFrame(
        retrieval, columns=["Поиск", "До лимита", "После лимита", "Пустых", f"Recall@{cfg.M}"]
    )
    return pd.Series(info), table.set_index("Метод"), recall.set_index("Поиск"), scores


def paired(scores, reference, alternative):
    delta = scores[alternative] - scores[reference]
    mean = delta.mean(0)
    # Нормальная аппроксимация для парных разностей по пользователям.
    radius = 1.96 * delta.std(0, ddof=1) / np.sqrt(len(delta))
    return np.array([mean, mean - radius, mean + radius]).T

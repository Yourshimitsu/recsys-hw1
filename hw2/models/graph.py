"""Поиск соседей по графу реакций и по заголовкам. Всё строится по H."""

import re
import numpy as np
from numba import njit, prange
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


@njit(cache=True)
def best_columns(ptr, idx, data, offset, k):
    chosen = np.full((len(ptr) - 1, k), -1, np.int32)
    weights = np.zeros(chosen.shape, np.float32)
    for r in range(len(ptr) - 1):
        ids, vals = chosen[r], weights[r]
        for j in range(ptr[r], ptr[r + 1]):
            col, s = idx[j], data[j]
            if col == r + offset or s <= 0 or s < vals[-1]:
                continue
            # При равенстве оценок выбираем меньший индекс статьи.
            p = k - 1
            if vals[p] == s and ids[p] < col:
                continue
            while p and (s > vals[p - 1] or (s == vals[p - 1] and col < ids[p - 1])):
                vals[p], ids[p] = vals[p - 1], ids[p - 1]
                p -= 1
            vals[p], ids[p] = s, col
    return chosen, weights


def nearest(left, right, k, block=512):
    ids, values = [], []
    for start in range(0, left.shape[0], block):
        m = (left[start : start + block] @ right).tocsr()
        i, v = best_columns(m.indptr, m.indices, m.data, start, k)
        ids.append(i)
        values.append(v)
    return np.vstack(ids), np.vstack(values)


def graph_walk(likes, width=128, k=72, restart=0.4, steps=3):
    """Усечённый Personalized PageRank. Строка без соседей остаётся пустой."""
    x = likes.astype(np.float32)
    user_deg = np.maximum(1, np.diff(x.indptr))
    xu = sparse.diags((1.0 / user_deg).astype("f")) @ x
    ids, mass = nearest(x.T.tocsr(), xu.tocsr(), width)
    n = len(ids)
    mass /= np.maximum(mass.sum(1, keepdims=True), 1e-12)
    transition = sparse.csr_matrix(
        (mass.ravel(), ids.clip(min=0).ravel(), np.arange(n + 1, dtype="i") * width), shape=(n, n)
    )
    transition.eliminate_zeros()
    transition.sort_indices()
    result = []
    for start in range(0, n, 384):
        stop = min(start + 384, n)
        initial = sparse.eye(n, format="csr", dtype="f")[start:stop]
        prob = initial
        for step in range(steps):
            prob = (1 - restart) * (prob @ transition) + restart * initial
            if 0 < step < steps - 1:  # ограничиваем фронт следующего шага
                ix, val = best_columns(prob.indptr, prob.indices, prob.data, -n, width)
                prob = sparse.csr_matrix(
                    (val.ravel(), ix.clip(min=0).ravel(), np.arange(len(ix) + 1) * width),
                    shape=prob.shape,
                )
                prob.eliminate_zeros()
        result.append(best_columns(prob.indptr, prob.indices, prob.data, start, k))
    return np.vstack([v[0] for v in result]), np.vstack([v[1] for v in result])


def tokenize_titles(titles):
    stop = set(
        "как что или для это вам при через него она они был где когда после почему который эта без может его своих меня про под так чем можно если вот всех уже все еще нет есть из-за быть самые этот самый между только".split()
    )
    return [
        " ".join(
            word[:6]
            for word in re.findall(r"[а-яёa-z0-9]{3,}", t.lower().replace("ё", "е"))
            if word not in stop
        )
        for t in titles
    ]


def title_matrix(titles):
    return TfidfVectorizer(
        min_df=2, max_df=0.025, dtype=np.float32, sublinear_tf=True
    ).fit_transform(tokenize_titles(titles))


@njit(cache=True, parallel=True)
def merge(by_graph, by_text, n_text):
    out = np.full((len(by_graph), by_graph.shape[1] + n_text), -1, np.int32)
    for i in prange(len(out)):
        out[i, : by_graph.shape[1]] = by_graph[i]
        j = by_graph.shape[1]
        for candidate in by_text[i]:
            if j == out.shape[1] or candidate == -1:
                break
            if candidate not in by_graph[i]:
                out[i, j] = candidate
                j += 1
    return out


def generate(likes, titles, graph_k=72, text_k=16, width=128, restart=0.4, steps=3):
    graph_ids, weights = graph_walk(likes, width, graph_k, restart, steps)
    tf = title_matrix(titles)
    text_ids, _ = nearest(tf, tf.T.tocsr(), text_k + graph_k)
    candidates = merge(graph_ids, text_ids, text_k)
    scores = np.zeros(candidates.shape, "f")
    scores[:, :graph_k] = weights
    return candidates, scores

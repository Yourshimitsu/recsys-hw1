"""Персональные кандидаты. В этом модуле нет доступа к тестовым оценкам."""

import heapq
import numpy as np
from numba import njit, prange
from .data import item_stats, positives
from .rank import classifier


@njit(cache=True, parallel=True)
def _pool(indptr, indices, like_ptr, like_ids, c, keep, rel, attr, walk, m, stats):
    n = len(indptr) - 1
    pool = np.full((n, m), -1, np.int32)
    agg = np.zeros((n, m, 7 if stats else 1), np.float32)
    size = np.zeros(n, np.int32)
    for block in prange((n + 511) // 512):
        seen = np.zeros(len(c), np.bool_)
        buffer = np.empty(len(c), np.int32)
        total = np.zeros((len(c), 7), np.float32)
        for u in range(block * 512, min(n, (block + 1) * 512)):
            for a in range(indptr[u], indptr[u + 1]):
                seen[indices[a]] = True
            used = 0
            for a in range(like_ptr[u], like_ptr[u + 1]):
                i = like_ids[a]
                for t in range(c.shape[1]):
                    j = c[i, t]
                    if j < 0 or seen[j] or not keep[i, t]:
                        continue
                    if total[j, 0] == 0:
                        buffer[used] = j
                        used += 1
                    # Ранг в исходном списке не меняется при удалении соседей.
                    total[j, 0] += 1.0 / (11 + t)
                    total[j, 1] += rel[i, t]
                    total[j, 2] += 1
                    if stats:
                        total[j, 3] += attr[i, t]
                        total[j, 4] = max(total[j, 4], rel[i, t])
                        total[j, 5] = max(total[j, 5], attr[i, t])
                        total[j, 6] += walk[i, t]
            size[u] = used
            heap = [(np.float32(0.0), np.int32(0)) for _ in range(0)]
            for a in range(used):
                j = buffer[a]
                entry = (total[j, 0], np.int32(-j))
                if len(heap) < m:
                    heapq.heappush(heap, entry)
                elif entry > heap[0]:
                    heapq.heapreplace(heap, entry)
            for a in range(len(heap) - 1, -1, -1):
                _, neg = heapq.heappop(heap)
                j = -neg
                pool[u, a] = j
                if stats:
                    for col in range(7):
                        agg[u, a, col] = total[j, col]
                else:
                    agg[u, a, 0] = total[j, 1] / np.sqrt(total[j, 2])
            for a in range(used):
                for col in range(7):
                    total[buffer[a], col] = 0
            for a in range(indptr[u], indptr[u + 1]):
                seen[indices[a]] = False
    return pool, agg, size


def pool(known, anchors, c, keep, rel, attr, walk, m, stats=True):
    return _pool(
        known.indptr,
        known.indices,
        anchors.indptr,
        anchors.indices,
        c,
        keep,
        rel,
        attr,
        walk,
        m,
        stats,
    )


def rank(pool_ids, scores, k):
    # Устойчивый порядок при одинаковых прогнозах сохраняет ранги поиска.
    order = np.argsort(np.where(pool_ids >= 0, -scores, np.inf), axis=1, kind="stable")[:, :k]
    return np.take_along_axis(pool_ids, order, axis=1)


@njit(cache=True)
def _popular(indptr, indices, order, k):
    out = np.full((len(indptr) - 1, k), -1, np.int32)
    seen = np.zeros(len(order), np.bool_)
    for u in range(len(out)):
        seen[indices[indptr[u] : indptr[u + 1]]] = True
        p = 0
        for j in order:
            if not seen[j]:
                out[u, p] = j
                p += 1
                if p == k:
                    break
        seen[indices[indptr[u] : indptr[u + 1]]] = False
    return out


def popular(known, k):
    counts = item_stats(known)[1]
    return _popular(known.indptr, known.indices, np.argsort(-counts, kind="stable"), k)


def user_features(u, j, agg, stats):
    shows, likes, n_seen, n_likes = stats
    votes = np.maximum(1, agg[:, 2])
    return np.column_stack(
        (
            agg,
            agg[:, 1] / votes,
            agg[:, 3] / votes,
            votes / np.maximum(n_likes[u], 1),
            shows[j],
            likes[j],
            (likes[j] + 5.0) / (shows[j] + 40.0),
            n_seen[u],
            n_likes[u],
            n_likes[u] / np.maximum(1, n_seen[u]),
        )
    ).astype("f")


def history_stats(known, anchors, item_counts):
    return (*item_counts, np.diff(known.indptr), np.diff(anchors.indptr))


def fit_final(known, anchors, fit, pool_ids, agg, item_counts, cfg):
    # Оценки этих пользователей не использовались для обучения парной модели.
    u, col = np.nonzero(pool_ids >= 0)
    j = pool_ids[u, col]
    y = np.asarray(fit[u, j]).ravel()
    mask = y > 0
    stats = history_stats(known, anchors, item_counts)
    xx = user_features(u[mask], j[mask], agg[u[mask], col[mask]], stats)
    model = classifier(cfg.seed, cfg.threads, cfg.final_depth, cfg.final_rounds)
    model.fit(xx, y[mask] - 1)
    # Отдельная задача: оценка присутствия статьи в следующей порции данных.
    # Неизвестные реакции никогда не становятся отрицательными примерами интереса.
    pos = np.random.default_rng(cfg.seed).choice(
        len(u), min(len(u), cfg.presence_sample), replace=False
    )
    present = classifier(cfg.seed, cfg.threads, cfg.final_depth, cfg.final_rounds)
    xx = user_features(u[pos], j[pos], agg[u[pos], col[pos]], stats)
    present.fit(xx, mask[pos].astype("b"))
    return (model, present, item_counts), np.bincount(y[mask] - 1), np.bincount(mask[pos])


def score_final(models, known, anchors, pool_ids, agg, cfg):
    model, present, item_counts = models
    out = np.zeros_like(pool_ids, dtype="f")
    reach = np.zeros_like(out)
    stats = history_stats(known, anchors, item_counts)
    for start in range(0, len(pool_ids), 2048):
        u, col = np.nonzero(pool_ids[start : start + 2048] >= 0)
        u += start
        xx = user_features(u, pool_ids[u, col], agg[u, col], stats)
        if len(xx):
            out[u, col] = model.predict_proba(xx, thread_count=cfg.threads)[:, 1]
            reach[u, col] = present.predict_proba(xx, thread_count=cfg.threads)[:, 1]
    return out, reach


def recommend(known, c, keep, rel, attr, walk, final_model, cfg, powers=(0.0, 0.5, 1.0)):
    anchors = positives(known)
    raw, s, nr = pool(known, anchors, c, c >= 0, rel, attr, walk, cfg.M, False)
    first = rank(raw, s[:, :, 0], cfg.K)
    del s
    filtered, agg, nf = pool(known, anchors, c, keep, rel, attr, walk, cfg.M)
    norm = np.sqrt(np.maximum(agg[:, :, 2], 1))
    score, reach = score_final(final_model, known, anchors, filtered, agg, cfg)
    predictions = {
        "Популярность": popular(known, cfg.K),
        "Связь без фильтра": first,
        "Связь после фильтра": rank(filtered, agg[:, :, 1] / norm, cfg.K),
        "Аттрактивность пар": rank(filtered, agg[:, :, 3] / norm, cfg.K),
    }
    for power in powers:
        predictions[f"CatBoost · β={power:g}"] = rank(filtered, score * reach**power, cfg.K)
    return predictions, (raw, filtered), (nr, nf)

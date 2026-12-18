"""Две оценки i2i-пары: связь статей и условная вероятность реакции."""

from dataclasses import dataclass
import numpy as np
from numba import njit, prange
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, roc_auc_score


def classifier(seed, threads, depth, rounds):
    return CatBoostClassifier(
        iterations=rounds,
        depth=depth,
        learning_rate=0.11,
        l2_leaf_reg=6,
        loss_function="Logloss",
        random_seed=seed,
        thread_count=threads,
        allow_writing_files=False,
        verbose=False,
        border_count=64,
    )


def predict(model, x, threads, extra=None):
    pred = np.zeros(x.shape[:2], "f")
    for start in range(0, len(x), 2048):
        sl = slice(start, start + 2048)
        m = x[sl].reshape(-1, x.shape[-1])
        if extra is not None:
            m = np.column_stack((m, extra[sl].ravel()))
        prob = model.predict_proba(m, thread_count=threads)[:, 1]
        pred[sl] = prob.reshape(pred[sl].shape)
    return pred


def relevance(c, x, lex, sem, ok, cfg):
    labels = (lex >= 0.12) | ((lex >= 0.035) & (sem >= 0.60))
    annotated = (c >= 0) & ok[:, None] & ok[c]
    rng = np.random.default_rng(cfg.seed)
    # Отложены целые списки. Оба конца обучающей пары принадлежат обучающей части.
    fold = rng.choice(3, size=len(c), p=[0.70, 0.15, 0.15])
    train = np.flatnonzero(annotated & (fold[:, None] == 0) & (fold[c] == 0))
    train = rng.choice(train, min(len(train), cfg.rel_sample), replace=False)
    model = classifier(cfg.seed, cfg.threads, cfg.rel_depth, cfg.rel_rounds)
    model.fit(x.reshape(-1, x.shape[-1])[train], labels.ravel()[train])
    score = predict(model, x, cfg.threads)
    score[c < 0] = 0
    calibration = annotated & (fold[:, None] == 1) & labels
    cutoff = float(np.quantile(score[calibration], 1 - cfg.keep_positive))
    kept = (c >= 0) & (score >= cutoff)
    control = annotated & (fold[:, None] == 2)
    assert not np.any(fold[train // c.shape[1]] == 2)
    stats = dict(
        train=len(train),
        calibration=int((annotated & (fold[:, None] == 1)).sum()),
        control=int(control.sum()),
        anchors=int((fold == 2).sum()),
        auc=roc_auc_score(labels[control], score[control]),
        ap=average_precision_score(labels[control], score[control]),
        cutoff=cutoff,
        retained=(labels & kept & control).sum() / labels[control].sum(),
    )
    return model, score, kept, labels, control, fold, stats


@njit(cache=True, parallel=True)
def _collect(ptr, anchors, obs_ptr, obs_ids, obs_y, c, kept, writes, offsets, pair, label):
    # Два прохода без материализации декартова произведения оценок и опор.
    for block in prange((len(ptr) - 2) // 512 + 1):
        lookup = np.zeros(len(c), np.int8)
        for u in range(block * 512, min((block + 1) * 512, len(ptr) - 1)):
            for j in range(obs_ptr[u], obs_ptr[u + 1]):
                lookup[obs_ids[j]] = obs_y[j]
            for a in range(ptr[u], ptr[u + 1]):
                i, count = anchors[a], 0
                for pos in range(c.shape[1]):
                    target = c[i, pos]
                    if target < 0 or not kept[i, pos] or lookup[target] == 0:
                        continue
                    if writes:
                        p = offsets[a] + count
                        pair[p] = i * c.shape[1] + pos
                        label[p] = lookup[target] - 1
                    count += 1
                if not writes:
                    offsets[a + 1] = count
            for j in range(obs_ptr[u], obs_ptr[u + 1]):
                lookup[obs_ids[j]] = 0


@dataclass
class Groups:
    offsets: np.ndarray
    pair: np.ndarray
    y: np.ndarray


def observed(likes, ratings, c, kept):
    args = (likes.indptr, likes.indices, ratings.indptr, ratings.indices, ratings.data, c, kept)
    offsets = np.zeros(likes.nnz + 1, np.int64)
    _collect(*args, False, offsets, np.empty(0, "i"), np.empty(0, "b"))
    np.cumsum(offsets, out=offsets)
    pair, y = np.empty(offsets[-1], "i"), np.empty(offsets[-1], "b")
    _collect(*args, True, offsets, pair, y)
    return Groups(offsets, pair, y)


def attraction(groups, x, rel, cfg):
    # Одна строка соответствует наблюдавшейся тройке (u, i, j).
    # Одинаковые пары разных пользователей остаются отдельными наблюдениями.
    selected = np.random.default_rng(cfg.seed).choice(
        len(groups.y), min(cfg.attr_sample, len(groups.y)), replace=False
    )
    ids = groups.pair[selected]
    train = np.column_stack((x.reshape(-1, x.shape[-1])[ids], rel.ravel()[ids]))
    model = classifier(cfg.seed, cfg.threads, cfg.attr_depth, cfg.attr_rounds)
    model.fit(train, groups.y[selected])
    score = predict(model, x, cfg.threads, rel)
    return model, score, np.bincount(groups.y[selected])


@njit(cache=True)
def _group_metrics(ptr, pair, label, score, candidates, k):
    discounts = 1 / np.log2(np.arange(k) + 2.0)
    ideal = np.cumsum(discounts)
    ndcg = np.full(len(ptr) - 1, np.nan)
    mixed = np.zeros(len(ndcg), np.bool_)
    for g in range(len(ndcg)):
        start, stop = ptr[g], ptr[g + 1]
        hits = 0
        dcg = 0.0
        for a in range(start, stop):
            if label[a] == 0:
                continue
            hits += 1
            ix = pair[a]
            rank = 0
            for b in range(start, stop):
                other = pair[b]
                if score[other] > score[ix] or (
                    score[other] == score[ix] and candidates[other] < candidates[ix]
                ):
                    rank += 1
            if rank < k:
                dcg += discounts[rank]
        if hits:
            ndcg[g] = dcg / ideal[min(k, hits) - 1]
            mixed[g] = hits < stop - start
    return ndcg, mixed


def group_metrics(groups, score, c, k=10):
    return _group_metrics(groups.offsets, groups.pair, groups.y, score.ravel(), c.ravel(), k)

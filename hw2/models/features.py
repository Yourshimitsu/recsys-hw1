"""Независимая разметка по тексту статьи и признаки для пар статей."""

import re
import numpy as np
from numba import njit, prange
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from .graph import title_matrix
from .data import item_stats, positives


@njit(cache=True, parallel=True)
def _dot(ptr, ix, v, pairs):
    out = np.zeros(pairs.shape, np.float32)
    for i in prange(len(pairs)):
        for t in range(pairs.shape[1]):
            j = pairs[i, t]
            if j < 0:
                continue
            a, b = ptr[i], ptr[j]
            s = 0.0
            while a < ptr[i + 1] and b < ptr[j + 1]:
                if ix[a] < ix[b]:
                    a += 1
                elif ix[a] > ix[b]:
                    b += 1
                else:
                    s += v[a] * v[b]
                    a += 1
                    b += 1
            out[i, t] = s
    return out


def pair_dot(x, pairs):
    x = x.tocsr()
    x.sort_indices()
    return _dot(x.indptr, x.indices, x.data, pairs)


def body_words(txt):
    return [word[:6] for word in re.findall("[а-яёa-z]{4,}", txt.lower().replace("ё", "е"))]


def label_scores(bodies, pairs, seed, dimensions=96):
    # Не используем эти признаки как входы обучаемых моделей.
    vectorizer = TfidfVectorizer(
        analyzer=body_words,
        max_df=0.08,
        min_df=12,
        max_features=60000,
        dtype=np.float32,
        sublinear_tf=True,
    )
    words = vectorizer.fit_transform(bodies)
    lsa = TruncatedSVD(n_components=dimensions, n_iter=5, random_state=seed)
    vectors = normalize(lsa.fit_transform(words))
    lexical = pair_dot(words, pairs)
    semantic = np.zeros_like(lexical)
    for start in range(0, len(pairs), 512):
        sl = slice(start, start + 512)
        semantic[sl] = np.einsum("ik,ijk->ij", vectors[sl], vectors[pairs[sl]])
    semantic[pairs < 0] = 0
    return lexical, semantic, np.diff(words.indptr) > 0


def pair_features(history, titles, candidates, walk):
    shows, likes = item_stats(history)
    smoothed = (likes + 40 * (likes.sum() / shows.sum())) / (shows + 40)
    col = candidates.clip(min=0)
    x = positives(history).T.tocsr()
    co = pair_dot(x, candidates)
    cos = co / np.sqrt((likes[:, None] + 8.0) * (likes[col] + 8.0))
    overlap = co / (np.minimum(likes[:, None], likes[col]) + 5.0)
    exposure = history.T.tocsr()
    exposure.data[:] = 1
    common = pair_dot(exposure, candidates)
    chars = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 3), min_df=4, max_df=0.12, dtype=np.float32
    ).fit_transform(titles)
    title = title_matrix(titles)
    lengths = np.asarray(list(map(len, titles)), dtype="f")
    values = {
        "ppr": walk,
        "word_cos": pair_dot(title, candidates),
        "char_cos": pair_dot(chars, candidates),
        "common_likes": co,
        "cos": cos,
        "overlap": overlap,
        "common_seen": common,
        "seen_cos": common / np.sqrt((shows[:, None] + 20.0) * (shows[col] + 20.0)),
        "joint_rate": (co + 0.2) / (common + 6),
        "source_likes": likes[:, None],
        "target_likes": likes[col],
        "target_seen": shows[col],
        "source_rate": smoothed[:, None],
        "target_rate": smoothed[col],
        "title_length": lengths[col],
        "length_delta": np.abs(lengths[:, None] - lengths[col]),
    }
    dense = np.empty((*candidates.shape, len(values)), np.float32)
    for k, v in enumerate(values.values()):
        dense[:, :, k] = v
    return dense, list(values)

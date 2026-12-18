"""Этапы с локальным кешем. Расчёт с нуля не требует предобученных весов."""

from dataclasses import dataclass, asdict
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits

from .data import texts, positives
from .features import pair_features, label_scores
from .graph import generate


@dataclass(frozen=True)
class Config:
    seed: int = 42
    graph_k: int = 72
    text_k: int = 16
    width: int = 128
    restart: float = 0.40
    steps: int = 3
    dimensions: int = 96
    keep_positive: float = 0.90
    rel_sample: int = 900_000
    rel_depth: int = 7
    rel_rounds: int = 130
    attr_sample: int = 1_500_000
    attr_depth: int = 7
    attr_rounds: int = 150
    final_depth: int = 6
    final_rounds: int = 130
    pair_fraction: float = 0.65
    presence_sample: int = 1_200_000
    M: int = 100
    K: int = 10
    threads: int = 6


def build(history, cache, cfg):
    cache = Path(cache)
    title, body = texts(cache, history.shape[1])
    with threadpool_limits(limits=cfg.threads, user_api="blas"):
        file = cache / "neighbors.npz"
        if not file.exists():
            c, s = generate(
                positives(history),
                title,
                cfg.graph_k,
                cfg.text_k,
                cfg.width,
                cfg.restart,
                cfg.steps,
            )
            np.savez(file, c=c, s=s)
        with np.load(file) as saved:
            c, s = saved["c"], saved["s"]
        file = cache / "label.npz"
        if not file.exists():
            print("Разметка по текстам…", flush=True)
            lex, sem, ok = label_scores(body, c, cfg.seed, cfg.dimensions)
            np.savez(file, lex=lex, sem=sem, ok=ok)
        del body
        with np.load(file) as saved:
            lex, sem, ok = saved["lex"], saved["sem"], saved["ok"]
        file = cache / "features.npy"
        if not file.exists():
            print("Признаки пар…", flush=True)
            f, names = pair_features(history, title, c, s)
            (cache / "features.json").write_text(json.dumps(names))
            np.save(file, f)
            del f
        feats = np.load(file, mmap_mode="r")
        names = json.loads((cache / "features.json").read_text())
    return title, c, feats, names, lex, sem, ok

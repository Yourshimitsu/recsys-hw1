"""Таблицы, иллюстрации и локальная выгрузка рекомендаций."""

import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
from .data import item_stats
from .rank import group_metrics
from .evaluation import check_lists

INK, BLUE, TEAL, ORANGE = "#182c46", "#4166a4", "#008372", "#c65c2a"


def style():
    pd.set_option("display.float_format", "{:,.5f}".format)
    pd.set_option("display.max_colwidth", 90)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "figure.dpi": 120,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#c5cfdb",
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.titlepad": 13,
            "axes.titlesize": 11,
            "ytick.major.size": 0,
            "axes.axisbelow": True,
        }
    )


def describe(part):
    count, likes = item_stats(part)
    return [
        int(np.count_nonzero(np.diff(part.indptr))),
        int((count > 0).sum()),
        part.nnz,
        int(part.nnz - likes.sum()),
        int(likes.sum()),
        likes.sum() / part.nnz,
    ]


COLUMNS = ["Пользователи", "Статьи", "Оценки", "Нули", "Единицы", "Доля единиц"]


def distributions(part):
    count, likes = item_stats(part)
    lengths = np.diff(part.indptr)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.25), layout="constrained")
    share = likes.sum() / part.nnz
    ax = axes[0]
    bars = ax.bar(["0", "1"], [1 - share, share], color=[BLUE, TEAL], width=0.63)
    ax.bar_label(bars, labels=[f"{1-share:.1%}", f"{share:.1%}"], padding=3)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("Доля оценок", loc="left")
    ax.set_xlabel("Значение оценки")
    for ax, values, title, caption in zip(
        axes[1:],
        [lengths, count],
        ["Длина истории", "Популярность статьи"],
        ["Оценок на пользователя", "Оценок на статью"],
    ):
        positive = values[values > 0]
        bins = np.geomspace(positive.min(), positive.max() + 1, 38)
        ax.hist(positive, bins=bins, color=BLUE, alpha=0.92, edgecolor="white", lw=0.4)
        ax.set_xscale("log")
        ax.axvline(np.median(positive), color=ORANGE, ls="--", lw=1.6)
        ax.set_title(title, loc="left")
        ax.set_xlabel(caption + " · лог. шкала")
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.text(
            0.96,
            0.91,
            f"Медиана {np.median(positive):.0f}",
            ha="right",
            transform=ax.transAxes,
            color=ORANGE,
            fontsize=9,
            weight="bold",
        )
    for ax in axes:
        ax.grid(axis="y", color="#e5ebf1")
    plt.show()
    return pd.DataFrame(
        [np.percentile(v, [0, 25, 50, 75, 95, 99, 100]) for v in [lengths, count, likes]],
        columns=["min", "p25", "p50", "p75", "p95", "p99", "max"],
        index=["История", "Оценки статьи", "Единицы статьи"],
    )


def filter_table(c, keep, control, labels, folds):
    rows = []
    for name, mask in [("До фильтра", c >= 0), ("После фильтра", keep)]:
        valid = mask & control
        rows.append(
            [
                name,
                int(mask.sum()),
                mask.sum(1).mean(),
                mask[folds == 2].sum(1).mean(),
                valid.sum(),
                labels[valid].mean(),
            ]
        )
    return pd.DataFrame(
        rows,
        columns=[
            "Списки",
            "Всего пар",
            "Длина · все",
            "Длина · контроль",
            "Размечено в контроле",
            "Доля связанных",
        ],
    ).set_index("Списки")


def group_table(groups, rel, attr, c, k):
    scores, mixed = group_metrics(groups, rel, c, k)
    alt, mixed2 = group_metrics(groups, attr, c, k)
    assert np.array_equal(mixed, mixed2)
    length = np.diff(groups.offsets)
    output = []
    for name, mask in [
        ("Есть единица", np.isfinite(scores)),
        ("Есть 0 и 1", mixed),
        ("Есть 0 и 1, от 5 оценок", mixed & (length >= 5)),
    ]:
        a, b = scores[mask], alt[mask]
        output.append([name, len(a), length[mask].mean(), a.mean(), b.mean(), (b - a).mean()])
    return pd.DataFrame(
        output, columns=["Группы", "Количество", "Ср. размер", "Связь", "Аттрактивность", "Разница"]
    ).set_index("Группы")


def example(i, titles, c, kept, rel, attr, labels):
    js = np.flatnonzero(kept[i])
    top_r = js[np.argsort(-rel[i, js], kind="stable")]
    top_a = js[np.argsort(-attr[i, js], kind="stable")]
    removed = np.flatnonzero((c[i] >= 0) & ~kept[i])[:2]
    selected = list(dict.fromkeys([*top_r[:3], *top_a[:3], *removed]))
    ranks = [{v: str(k + 1) for k, v in enumerate(pos)} for pos in (top_r, top_a)]
    print("Опорная статья —", titles[i])
    rows = []
    for j in selected:
        title = titles[c[i, j]]
        rows.append(
            [
                title[:68] + ("…" if len(title) > 68 else ""),
                int(labels[i, j]),
                round(float(rel[i, j]), 3),
                round(float(attr[i, j]), 3),
                ranks[0].get(j, "отсев"),
                ranks[1].get(j, "отсев"),
            ]
        )
    return pd.DataFrame(rows, columns=["Кандидат", "Метка", "R", "A", "Место R", "Место A"])


def compare(table):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.15), layout="constrained", sharey=True)
    colors = ["#9aabbe", "#8099bf", BLUE, "#2c527c", TEAL]
    for ax, name in zip(axes, table.columns[:2]):
        values = table[name].to_numpy()
        bars = ax.barh(table.index, values, color=colors, height=0.60)
        ax.set_title(name, loc="left")
        ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=9)
        ax.set_xlim(0, max(values) * 1.31)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis="x", color="#e5ebf1")
    axes[0].invert_yaxis()
    plt.show()


def export_top10(cache, predictions, known):
    """Отдельная выгрузка для применения, без доступа к отложенным данным."""
    users, items = np.load(cache / "users.npy"), np.load(cache / "items.npy")
    top = list(predictions.values())[-1].copy()
    pop = predictions["Популярность"]
    short = np.flatnonzero((top < 0).any(1))
    for u in short:
        picked = list(top[u][top[u] >= 0])
        picked.extend(j for j in pop[u] if j not in picked)
        top[u] = picked[: top.shape[1]]
    assert np.all(top >= 0)
    check_lists(top, known)
    with (cache / "top10.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["userId", *[f"item_{i+1}" for i in range(top.shape[1])]])
        for u, ids in zip(users, top):
            writer.writerow([u, *items[ids]])
    return len(short)

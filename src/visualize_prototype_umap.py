"""
用 UMAP 检查 25 组“利好 / 利空”配对原型的可分性。

输入是 calculate_factor.py 已经生成的字典原型质心缓存（50 × 512）：
前 25 行是利好原型，后 25 行是利空原型，`i` 与 `25 + i` 是同一主题的配对。
脚本同时输出：
  1. 论文配色的 UMAP 散点图；
  2. 每个点的主题、模板、原始 / 展示坐标（CSV）；
  3. 原空间和 UMAP 空间的邻域 / 轮廓系数等诊断指标（JSON）。

运行：
    python src/visualize_prototype_umap.py

如缺少 UMAP：
    python -m pip install umap-learn
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_DEPS = PROJECT_ROOT / ".pydeps"

# 本机早先用 --target .pydeps 安装了 umap-learn；里面还有旧的 scipy 二进制，
# 必须追加到搜索路径末尾，避免覆盖系统环境中可用的 scipy / sklearn。
if LOCAL_DEPS.is_dir():
    sys.path.append(str(LOCAL_DEPS))

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

try:
    import umap
except ImportError as exc:  # pragma: no cover - 只用于给出清晰的安装提示
    raise SystemExit(
        "缺少 umap-learn。请先运行：python -m pip install umap-learn"
    ) from exc

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

try:
    from calculate_factor import (
        CACHE_DIR,
        NEGATIVE_TEMPLATE_GROUPS,
        POSITIVE_TEMPLATE_GROUPS,
        compute_total_interpretation,
    )
except ModuleNotFoundError:  # 支持 python -m src.visualize_prototype_umap
    from src.calculate_factor import (
        CACHE_DIR,
        NEGATIVE_TEMPLATE_GROUPS,
        POSITIVE_TEMPLATE_GROUPS,
        compute_total_interpretation,
    )


DEFAULT_INPUT = CACHE_DIR / "dict_proto_embeddings.npy"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "visualization" / "prototype_umap.png"

# 与论文截图接近的暖白底色、墨色文字、绿 / 红互斥配色。
BG = "#F5F0E6"
INK = "#22231F"
MUTED = "#67645D"
RULE = "#24241F"
POSITIVE = "#70A94D"
NEGATIVE = "#E05248"
POSITIVE_DARK = "#3F7432"
NEGATIVE_DARK = "#A93B32"
CARD_BG = "#FBF8F1"
CARD_EDGE = "#D9D1C3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="对 25 组好坏信息配对原型做 UMAP 可视化，并输出可分性诊断。"
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="50×512 原型质心缓存")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="输出 PNG 路径")
    parser.add_argument(
        "--metric",
        choices=("euclidean", "cosine"),
        default="euclidean",
        help="UMAP 距离度量（默认 euclidean，即 UMAP 默认值）",
    )
    parser.add_argument("--n-neighbors", type=int, default=15, help="UMAP 局部邻域大小")
    parser.add_argument("--min-dist", type=float, default=0.10, help="UMAP 最小嵌入距离")
    parser.add_argument("--seed", type=int, default=42, help="UMAP 随机种子")
    return parser.parse_args()


def load_prototypes(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取并校验原型；返回单位化向量、正负标签和主题编号。"""
    prototypes = np.load(path)
    n_positive = len(POSITIVE_TEMPLATE_GROUPS)
    n_negative = len(NEGATIVE_TEMPLATE_GROUPS)
    if n_positive != n_negative:
        raise ValueError("利好与利空原型组数不一致，无法一一配对。")
    expected = 2 * n_positive
    if prototypes.ndim != 2 or prototypes.shape[0] != expected:
        raise ValueError(
            f"原型缓存形状为 {prototypes.shape}，预期为 ({expected}, 嵌入维度)。"
            "如改动过模板，请删除 dict_proto_embeddings.npy 后重跑 calculate_factor.py。"
        )
    if not np.isfinite(prototypes).all():
        raise ValueError("原型缓存含 NaN 或无穷大。")
    norms = np.linalg.norm(prototypes, axis=1, keepdims=True)
    if (norms < 1e-12).any():
        raise ValueError("原型缓存中存在零向量。")
    unit = prototypes / norms
    labels = np.r_[np.ones(n_positive, dtype=int), np.zeros(n_negative, dtype=int)]
    topic_ids = np.r_[np.arange(1, n_positive + 1), np.arange(1, n_negative + 1)]
    return unit.astype(np.float32), labels, topic_ids


def nearest_neighbor_same_polarity(
    points: np.ndarray, labels: np.ndarray, metric: str
) -> tuple[float, np.ndarray]:
    """每个原型最近的其他原型与之同极性的比例。"""
    neighbors = (
        NearestNeighbors(n_neighbors=2, metric=metric).fit(points).kneighbors(points, return_distance=False)
    )
    nearest = neighbors[:, 1]
    return float(np.mean(labels[nearest] == labels)), nearest


def separation_metrics(
    unit_prototypes: np.ndarray,
    projection: np.ndarray,
    labels: np.ndarray,
    n_groups: int,
    score_diagnostics: dict[str, float],
) -> dict:
    """保存可复现的数值诊断，避免只凭 UMAP 图判断“分得开”。"""
    pos = unit_prototypes[:n_groups]
    neg = unit_prototypes[n_groups:]
    pos_mean = pos.mean(axis=0)
    neg_mean = neg.mean(axis=0)
    within_pos = (pos @ pos.T)[np.triu_indices(n_groups, k=1)]
    within_neg = (neg @ neg.T)[np.triu_indices(n_groups, k=1)]
    cross = pos @ neg.T
    matched = np.diag(cross)
    original_accuracy, _ = nearest_neighbor_same_polarity(
        unit_prototypes, labels, metric="cosine"
    )
    projection_accuracy, _ = nearest_neighbor_same_polarity(
        projection, labels, metric="euclidean"
    )
    function = lambda values: {
        "median": round(float(np.median(values)), 4),
        "min": round(float(np.min(values)), 4),
        "max": round(float(np.max(values)), 4),
    }
    return {
        "n_prototypes": int(len(labels)),
        "n_matched_pairs": int(n_groups),
        "embedding_dimension": int(unit_prototypes.shape[1]),
        "original_space": {
            "silhouette_euclidean": round(
                float(silhouette_score(unit_prototypes, labels)), 4
            ),
            "silhouette_cosine": round(
                float(silhouette_score(unit_prototypes, labels, metric="cosine")), 4
            ),
            "nearest_neighbor_same_polarity_accuracy": round(original_accuracy, 4),
            "nearest_neighbor_same_polarity_count": int(round(original_accuracy * len(labels))),
            "centroid_cosine_positive_negative": round(
                float(
                    (pos_mean @ neg_mean)
                    / (np.linalg.norm(pos_mean) * np.linalg.norm(neg_mean))
                ),
                4,
            ),
            "cosine_similarity_within_positive": function(within_pos),
            "cosine_similarity_within_negative": function(within_neg),
            "cosine_similarity_cross_polarity": function(cross.ravel()),
            "cosine_similarity_matched_pair": function(matched),
        },
        "umap_2d": {
            "silhouette_euclidean": round(float(silhouette_score(projection, labels)), 4),
            "nearest_neighbor_same_polarity_accuracy": round(projection_accuracy, 4),
            "nearest_neighbor_same_polarity_count": int(
                round(projection_accuracy * len(labels))
            ),
        },
        "existing_direction_scoring_on_the_50_prototypes": score_diagnostics,
    }


def wrap_example(sentence: str, width: int = 17) -> str:
    """中文样例优先在逗号处换行，避免把句末的一两个字单独挤到下一行。"""
    if len(sentence) <= width:
        return sentence
    if "，" in sentence:
        left, right = sentence.split("，", 1)
        if len(left) + 1 <= width and len(right) <= width:
            return f"{left}，\n{right}"
    return "\n".join(textwrap.wrap(sentence, width=width))


def draw_figure(
    units: np.ndarray,
    projection: np.ndarray,
    labels: np.ndarray,
    topic_ids: np.ndarray,
    metrics: dict,
    args: argparse.Namespace,
    output: Path,
) -> None:
    n_groups = int(metrics["n_matched_pairs"])
    # UMAP 坐标轴方向、平移本无含义；两轴共用同一个平移和缩放，保持相对布局。
    center = projection.mean(axis=0)
    scale = projection.std()
    display = (projection - center) / scale

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Microsoft YaHei", "SimHei"],
            "axes.unicode_minus": False,
        }
    )

    fig = plt.figure(figsize=(13.5, 7.2), dpi=200, facecolor=BG)
    ax = fig.add_axes([0.065, 0.175, 0.625, 0.675], facecolor=BG)

    pos_idx = np.flatnonzero(labels == 1)
    neg_idx = np.flatnonzero(labels == 0)

    # 细灰线把同一主题的正 / 负原型连起来，直接显示“配对基准”的结构。
    for p, n in zip(pos_idx, neg_idx):
        ax.plot(
            [display[p, 0], display[n, 0]],
            [display[p, 1], display[n, 1]],
            color="#817D74",
            lw=0.85,
            alpha=0.32,
            zorder=0,
        )
    ax.scatter(
        display[pos_idx, 0],
        display[pos_idx, 1],
        s=70,
        c=POSITIVE,
        edgecolors="#3E4B34",
        linewidths=0.55,
        zorder=3,
    )
    ax.scatter(
        display[neg_idx, 0],
        display[neg_idx, 1],
        s=70,
        c=NEGATIVE,
        edgecolors="#63372F",
        linewidths=0.55,
        zorder=3,
    )

    # 让点与坐标轴、标题之间留白；范围根据数据自适应。
    x_min, x_max = np.min(display[:, 0]), np.max(display[:, 0])
    y_min, y_max = np.min(display[:, 1]), np.max(display[:, 1])
    x_pad, y_pad = 0.10 * (x_max - x_min), 0.12 * (y_max - y_min)
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)
    ax.set_xlabel("UMAP 1", fontsize=9.5, color=MUTED, labelpad=7)
    ax.set_ylabel("UMAP 2", fontsize=9.5, color=MUTED, labelpad=7)
    ax.tick_params(axis="both", colors=MUTED, labelsize=8.4, length=3, width=0.6)
    ax.grid(False)
    for name in ("top", "right"):
        ax.spines[name].set_visible(False)
    for name in ("left", "bottom"):
        ax.spines[name].set_color("#B7B0A4")
        ax.spines[name].set_linewidth(0.75)

    # ---------- 页首：粗线、标题、说明 ----------
    fig.add_artist(
        Line2D([0.045, 0.955], [0.975, 0.975], transform=fig.transFigure,
               color=RULE, lw=2.2, solid_capstyle="butt")
    )
    fig.text(
        0.045, 0.953,
        "PAIRED SENTIMENT PROTOTYPES IN UMAP SPACE",
        ha="left", va="top", fontsize=20.5, fontweight="bold", color=INK,
    )
    fig.text(
        0.047, 0.908,
        "25 matched topics  ·  green = positive, red = negative  ·  grey lines join each positive–negative pair",
        ha="left", va="top", fontsize=10.5, color=MUTED,
    )

    # ---------- 右侧：一个配对样例 + 三个关键读数（与原图旁注相呼应）----------
    side = fig.add_axes([0.727, 0.165, 0.235, 0.675], facecolor="none")
    side.set_xlim(0, 1)
    side.set_ylim(0, 1)
    side.axis("off")
    side.text(0.0, 0.995, "MATCHED-PAIR EXAMPLES", ha="left", va="top",
              fontsize=9.3, fontweight="bold", color=INK)

    # 选二维 UMAP 中相距最远的一对，作为可读的示例（不改变任何聚类结果）。
    example = int(np.argmax(np.linalg.norm(display[:n_groups] - display[n_groups:], axis=1)))
    example_pos = POSITIVE_TEMPLATE_GROUPS[example][0]
    example_neg = NEGATIVE_TEMPLATE_GROUPS[example][0]
    for y0, fill, dark, tag, sentence, offset in (
        (0.655, POSITIVE, POSITIVE_DARK, "POSITIVE PROTOTYPE", example_pos, 0),
        (0.342, NEGATIVE, NEGATIVE_DARK, "NEGATIVE PROTOTYPE", example_neg, n_groups),
    ):
        side.add_patch(
            Rectangle((0.0, y0), 1.0, 0.275, transform=side.transAxes,
                      facecolor=CARD_BG, edgecolor=CARD_EDGE, lw=0.8, zorder=0)
        )
        side.add_patch(
            Rectangle((0.0, y0), 0.017, 0.275, transform=side.transAxes,
                      facecolor=fill, edgecolor="none", zorder=1)
        )
        side.text(0.065, y0 + 0.225,
                  f"●  {tag}  ·  TOPIC {topic_ids[example + offset]:02d}",
                  ha="left", va="center", fontsize=8.6, fontweight="bold", color=dark)
        wrapped = wrap_example(sentence)
        side.text(0.065, y0 + 0.145, wrapped, ha="left", va="center",
                  fontsize=12.2, color=INK, linespacing=1.55,
                  fontfamily="Microsoft YaHei")

    side.text(0.0, 0.275, "SEPARATION CHECK", ha="left", va="center",
              fontsize=9.3, fontweight="bold", color=INK)
    original = metrics["original_space"]
    two_d = metrics["umap_2d"]
    score = metrics["existing_direction_scoring_on_the_50_prototypes"]
    stats = (
        ("Original 512-D", f"1-NN {original['nearest_neighbor_same_polarity_accuracy']:.0%}"
                           f"  ·  silhouette {original['silhouette_cosine']:.2f}"),
        ("UMAP 2-D", f"1-NN {two_d['nearest_neighbor_same_polarity_accuracy']:.0%}"
                     f"  ·  silhouette {two_d['silhouette_euclidean']:.2f}"),
        ("Existing score", f"{score['sign_correct']} / {score['n_prototypes']} prototypes sign-correct"),
    )
    for y, (left, right) in zip((0.215, 0.150, 0.085), stats):
        side.text(0.0, y, left, ha="left", va="center", fontsize=8.7, color=MUTED)
        side.text(1.0, y, right, ha="right", va="center", fontsize=8.7, color=INK)
    side.plot([0, 1], [0.123, 0.123], transform=side.transAxes, color=CARD_EDGE, lw=0.55)
    side.plot([0, 1], [0.056, 0.056], transform=side.transAxes, color=CARD_EDGE, lw=0.55)
    side.text(0.0, 0.026, "1-NN: nearest neighbour has the same polarity.",
              ha="left", va="bottom", fontsize=7.4, color=MUTED)

    # ---------- 图例 / 方法脚注 ----------
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=POSITIVE,
               markeredgecolor="#3E4B34", markeredgewidth=0.55, markersize=8.3,
               label="Positive prototype (25)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=NEGATIVE,
               markeredgecolor="#63372F", markeredgewidth=0.55, markersize=8.3,
               label="Negative prototype (25)"),
        Line2D([0], [0], color="#817D74", lw=1.1, alpha=0.55, label="Matched topic pair"),
    ]
    ax.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.165),
        ncol=3, frameon=False, fontsize=9.6, labelcolor=INK,
        handlelength=1.3, columnspacing=1.5, handletextpad=0.55, borderaxespad=0,
    )
    source_line = (
        "DATA  50 prototype centroids (BGE-small-zh-v1.5, 512-D)   |   "
        f"METHOD  UMAP(n_neighbors={args.n_neighbors}, min_dist={args.min_dist:.2f}, "
        f"metric={args.metric}, seed={args.seed})   |   "
        "DISPLAY  both axes share one centre and scale; positions are illustrative, not a classifier"
    )
    fig.text(0.047, 0.029, source_line, ha="left", va="bottom",
             fontsize=7.7, color=MUTED)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor=BG)
    plt.close(fig)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    units, labels, topic_ids = load_prototypes(args.input)
    n_groups = len(POSITIVE_TEMPLATE_GROUPS)
    if not 2 <= args.n_neighbors <= len(units) - 1:
        raise SystemExit("--n-neighbors 必须在 2 到原型数 − 1 之间。")

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        reducer = umap.UMAP(
            n_neighbors=args.n_neighbors,
            min_dist=args.min_dist,
            metric=args.metric,
            random_state=args.seed,
            n_jobs=1,
        )
        projection = reducer.fit_transform(units)

    scores = compute_total_interpretation(units, units)
    pos_scores, neg_scores = scores[:n_groups], scores[n_groups:]
    score_diagnostics = {
        "n_prototypes": int(len(scores)),
        "sign_correct": int(np.sum((scores > 0) == (labels == 1))),
        "positive_min": round(float(pos_scores.min()), 4),
        "positive_max": round(float(pos_scores.max()), 4),
        "negative_min": round(float(neg_scores.min()), 4),
        "negative_max": round(float(neg_scores.max()), 4),
    }
    metrics = separation_metrics(units, projection, labels, n_groups, score_diagnostics)
    metrics["umap_parameters"] = {
        "n_neighbors": args.n_neighbors,
        "min_dist": args.min_dist,
        "metric": args.metric,
        "random_state": args.seed,
    }

    output = args.output.resolve()
    draw_figure(units, projection, labels, topic_ids, metrics, args, output)

    # 同一主文件名输出坐标和指标，便于复查和重画。
    csv_path = output.with_suffix(".csv")
    json_path = output.with_name(output.stem + "_metrics.json")
    display = (projection - projection.mean(axis=0)) / projection.std()
    rows = []
    for i in range(len(units)):
        is_pos = bool(labels[i] == 1)
        template = (POSITIVE_TEMPLATE_GROUPS if is_pos else NEGATIVE_TEMPLATE_GROUPS)[topic_ids[i] - 1][0]
        rows.append(
            {
                "prototype_id": f"{'positive' if is_pos else 'negative'}_{topic_ids[i]:02d}",
                "polarity": "positive" if is_pos else "negative",
                "topic_id": int(topic_ids[i]),
                "first_template": template,
                "umap_1": float(projection[i, 0]),
                "umap_2": float(projection[i, 1]),
                "plot_x": float(display[i, 0]),
                "plot_y": float(display[i, 1]),
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    json_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    original = metrics["original_space"]
    two_d = metrics["umap_2d"]
    print(f"[UMAP] n_neighbors={args.n_neighbors}, min_dist={args.min_dist:.2f}, "
          f"metric={args.metric}, seed={args.seed}")
    print(f"[原空间 512-D] cosine silhouette={original['silhouette_cosine']:.3f}; "
          f"1-NN 同极性={original['nearest_neighbor_same_polarity_count']}/50 "
          f"({original['nearest_neighbor_same_polarity_accuracy']:.0%})")
    print(f"[UMAP 2-D] silhouette={two_d['silhouette_euclidean']:.3f}; "
          f"1-NN 同极性={two_d['nearest_neighbor_same_polarity_count']}/50 "
          f"({two_d['nearest_neighbor_same_polarity_accuracy']:.0%})")
    print(f"[现有方向轴打分] 符号正确={score_diagnostics['sign_correct']}/50")
    print(f"[输出] {output}")
    print(f"[输出] {csv_path}")
    print(f"[输出] {json_path}")


if __name__ == "__main__":
    main()

"""对比新基准 synthetic_data（128 对拟真新闻）与旧基准（25 组短句原型）的几何、情绪与回测效果。

输出到 data/comparison/：
  - benchmark_comparison.json：完整的几何、新闻级得分、弱标签一致率、多口径 RankIC 与回测对比
  - benchmark_comparison_summary.csv：核心指标对比表
  - synthetic_umap.png：128 对新拟真基准的 UMAP 可视化（与旧版 prototype_umap.png 对照）
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
LOCAL_DEPS = PROJECT_ROOT / ".pydeps"
if LOCAL_DEPS.is_dir():
    sys.path.append(str(LOCAL_DEPS))

import calculate_factor as cf

OUT_DIR = PROJECT_ROOT / "data" / "comparison"


def nw_tstat(x, lag: int) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return float("nan")
    mu = x.mean()
    xc = x - mu
    var = np.dot(xc, xc) / n
    for l in range(1, lag + 1):
        var += 2.0 * (1.0 - l / (lag + 1.0)) * (np.dot(xc[l:], xc[:-l]) / n)
    return float(mu / np.sqrt(max(var, 1e-18) / n))


def geom_metrics(dict_emb: np.ndarray, name: str) -> dict:
    n = dict_emb.shape[0] // 2
    pos, neg = dict_emb[:n], dict_emb[n:]
    y = np.array([1] * n + [-1] * n)
    c_pos = pos.mean(0)
    c_pos /= np.linalg.norm(c_pos)
    c_neg = neg.mean(0)
    c_neg /= np.linalg.norm(c_neg)
    global_cos = float(np.dot(c_pos, c_neg))
    cos_cross = pos @ neg.T
    pair_cos = np.diag(cos_cross)
    iu_p = pos @ pos.T
    wp = iu_p[np.triu_indices(n, 1)]
    iu_n = neg @ neg.T
    wn = iu_n[np.triu_indices(n, 1)]
    sil_e = float(silhouette_score(dict_emb, y, metric="euclidean"))
    sil_c = float(silhouette_score(dict_emb, y, metric="cosine"))
    nn = NearestNeighbors(n_neighbors=2, metric="cosine").fit(dict_emb)
    idx = nn.kneighbors(dict_emb, return_distance=False)[:, 1]
    nn_acc = float((y[idx] == y).mean())
    sc_self = cf.compute_total_interpretation(dict_emb, dict_emb, scoring="argmax_pair")
    sign_ok = int((sc_self[:n] > 0).sum() + (sc_self[n:] < 0).sum())
    return {
        "name": name,
        "n_pairs": int(n),
        "global_centroid_cos": round(global_cos, 4),
        "matched_pair_cos_mean": round(float(pair_cos.mean()), 4),
        "matched_pair_cos_median": round(float(np.median(pair_cos)), 4),
        "matched_pair_cos_min": round(float(pair_cos.min()), 4),
        "matched_pair_cos_max": round(float(pair_cos.max()), 4),
        "matched_pair_gt_0_8": f"{int((pair_cos > 0.8).sum())}/{n} ({(pair_cos > 0.8).mean():.1%})",
        "within_pos_cos_med": round(float(np.median(wp)), 4),
        "within_neg_cos_med": round(float(np.median(wn)), 4),
        "cross_cos_med": round(float(np.median(cos_cross)), 4),
        "silhouette_euclidean": round(sil_e, 4),
        "silhouette_cosine": round(sil_c, 4),
        "nn1_same_polarity_acc": round(nn_acc, 4),
        "self_sign_correct": f"{sign_ok}/{2 * n}",
        "self_pos_min_max": [round(float(sc_self[:n].min()), 4), round(float(sc_self[:n].max()), 4)],
        "self_neg_min_max": [round(float(sc_self[n:].min()), 4), round(float(sc_self[n:].max()), 4)],
    }


def eval_mat(fac: np.ndarray, rmat: np.ndarray, act_mask: np.ndarray, lag: int = 1, min_n: int = 50) -> dict:
    ics, spreads = [], []
    q_rets = {k: [] for k in range(5)}
    for t in range(fac.shape[1]):
        a = act_mask[:, t] & np.isfinite(fac[:, t]) & np.isfinite(rmat[:, t])
        n = int(a.sum())
        if n < min_n:
            continue
        x, y = fac[a, t], rmat[a, t]
        if np.std(x) == 0 or np.std(y) == 0:
            continue
        rx, ry = rankdata(x), rankdata(y)
        ic = float(np.corrcoef(rx, ry)[0, 1])
        if not np.isfinite(ic):
            continue
        ics.append(ic)
        ro = rankdata(x, method="ordinal")
        q = np.minimum(np.floor((ro - 1) * 5 / n).astype(int), 4)
        for k in range(5):
            q_rets[k].append(float(y[q == k].mean()))
        spreads.append(float((y[q == 4].mean() - y[q == 0].mean()) * 1e4))
    ics_arr = np.asarray(ics, dtype=float)
    return {
        "n_days": int(len(ics_arr)),
        "IC_mean": round(float(ics_arr.mean()), 5),
        "IC_std": round(float(ics_arr.std(ddof=1)), 5),
        "ICIR": round(float(ics_arr.mean() / ics_arr.std(ddof=1)), 4),
        "t_NW": round(nw_tstat(ics_arr, lag), 2),
        "pos_ratio": round(float((ics_arr > 0).mean()), 4),
        "Q5_minus_Q1_bps": round(float(np.mean(spreads)), 2),
        "Q_bps": [round(float(np.mean(q_rets[k]) * 1e4), 2) for k in range(5)],
    }


def make_ema_mat(work: pd.DataFrame, col: str, codes: list[str], sig_dates: pd.DatetimeIndex, decay: float, gain: float):
    piv = (
        work.groupby(["Stkcd", "signal_date"])[col]
        .sum()
        .unstack("signal_date")
        .reindex(index=codes, columns=sig_dates)
        .fillna(0.0)
    )
    m = piv.to_numpy(dtype=np.float64)
    e = np.zeros_like(m)
    e[:, 0] = gain * m[:, 0]
    for t in range(1, m.shape[1]):
        e[:, t] = decay * e[:, t - 1] + gain * m[:, t]
    return m, e


def plot_synthetic_umap(dict_syn: np.ndarray, pos_df: pd.DataFrame, out_path: Path) -> dict | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import umap
    except Exception as err:
        print(f"跳过 UMAP 绘图：{err}")
        return None

    os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="euclidean", random_state=42)
    coords = reducer.fit_transform(dict_syn)
    n = dict_syn.shape[0] // 2
    y = np.array([1] * n + [-1] * n)
    sil_u = float(silhouette_score(coords, y, metric="euclidean"))
    nn = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(coords)
    idx = nn.kneighbors(coords, return_distance=False)[:, 1]
    nn_u = float((y[idx] == y).mean())

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # 双子图对照：左 = 旧版 25 对短句原型，右 = 新版 128 对拟真合成新闻
    d_old = np.load(cf.CACHE_DIR / "dict_proto_embeddings.npy")
    reducer_old = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="euclidean", random_state=42)
    coords_old = reducer_old.fit_transform(d_old)
    y_old = np.array([1] * 25 + [-1] * 25)
    sil_old_u = float(silhouette_score(coords_old, y_old, metric="euclidean"))
    nn_old = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(coords_old)
    idx_old = nn_old.kneighbors(coords_old, return_distance=False)[:, 1]
    nn_old_u = float((y_old[idx_old] == y_old).mean())

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4), facecolor="#F5F0E6")
    panels = [
        (axes[0], coords_old, 25, "旧版 25 对短句原型 (50 点)", sil_old_u, nn_old_u),
        (axes[1], coords, n, f"新版 {n} 对拟真基准新闻 ({2*n} 点)", sil_u, nn_u),
    ]
    for ax, c, npair, title, sil_v, nn_v in panels:
        ax.set_facecolor("#FBF8F1")
        for i in range(npair):
            ax.plot([c[i, 0], c[npair + i, 0]], [c[i, 1], c[npair + i, 1]], color="#B7B0A1", alpha=0.32, lw=0.7, zorder=1)
        ax.scatter(c[:npair, 0], c[:npair, 1], s=38 if npair > 40 else 58, c="#2E7D4F", edgecolors="white", lw=0.5, label="利好 (Positive)", zorder=3)
        ax.scatter(c[npair:, 0], c[npair:, 1], s=38 if npair > 40 else 58, c="#B84239", edgecolors="white", lw=0.5, label="利空 (Negative)", zorder=3)
        ax.set_title(f"{title}\n2D Silhouette={sil_v:.3f} | 1-NN 同极性={nn_v:.1%}", fontsize=11.5, fontweight="bold", color="#22231F", pad=10)
        ax.set_xlabel("UMAP-1", fontsize=9.5, color="#55524B")
        ax.set_ylabel("UMAP-2", fontsize=9.5, color="#55524B")
        ax.tick_params(colors="#67645D", labelsize=8.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#9E988B")
        ax.legend(frameon=False, fontsize=9, loc="best")
        ax.grid(alpha=0.22, color="#B7B0A1", linestyle="--")

    fig.suptitle("基准文本句向量空间 UMAP 可分性对比（BAAI/bge-small-zh-v1.5，相同参数）", fontsize=13.5, fontweight="bold", color="#22231F", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return {
        "old_umap_silhouette": round(sil_old_u, 4),
        "old_umap_nn1_acc": round(nn_old_u, 4),
        "syn_umap_silhouette": round(sil_u, 4),
        "syn_umap_nn1_acc": round(nn_u, 4),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 可选加载透明金融词典（只读引用，用于独立弱标签校验）
    dm_src = Path(r"C:\Users\80909\.gemini\antigravity\brain\d81a94ef-07e5-49d1-a968-8777b6a27d08\scratch\2026-DataMining\src")
    has_lex = (dm_src / "sentiment.py").exists()
    if has_lex:
        sys.path.append(str(dm_src))
        from sentiment import clean_text_for_sentiment, score_lexicon, weak_labels

    d_old = np.load(cf.CACHE_DIR / "dict_proto_embeddings.npy")
    d_syn = np.load(cf.CACHE_DIR / "dict_synthetic_embeddings.npy")
    pos_df, neg_df = cf.load_synthetic_benchmarks()

    # 衍生对照：8 大主题质心 & 全局单一正负轴
    topics = sorted(pos_df["topic"].unique())
    tp_p, tp_n = [], []
    for tp in topics:
        m = (pos_df["topic"] == tp).to_numpy()
        vp = d_syn[:128][m].mean(0)
        vp /= np.linalg.norm(vp)
        vn = d_syn[128:][m].mean(0)
        vn /= np.linalg.norm(vn)
        tp_p.append(vp)
        tp_n.append(vn)
    d_syn8 = np.vstack([tp_p, tp_n]).astype(np.float32)

    gp = d_syn[:128].mean(0)
    gp /= np.linalg.norm(gp)
    gn = d_syn[128:].mean(0)
    gn /= np.linalg.norm(gn)
    d_syn1 = np.vstack([gp, gn]).astype(np.float32)

    geometry = {
        "proto25_orig": geom_metrics(d_old, "proto25_orig"),
        "synthetic128_orig": geom_metrics(d_syn, "synthetic128_orig"),
        "synthetic8_topic_centroid": geom_metrics(d_syn8, "synthetic8_topic_centroid"),
        "synthetic1_global_axis": {"name": "synthetic1_global_axis", "n_pairs": 1, "global_centroid_cos": round(float(np.dot(gp, gn)), 4)},
    }
    print("=== 1. 嵌入空间几何对比 ===")
    for k, v in geometry.items():
        print(f"  {k}: {v}")

    umap_metrics = plot_synthetic_umap(d_syn, pos_df, OUT_DIR / "benchmark_umap_compare.png")
    if umap_metrics:
        print(f"  UMAP compare: {umap_metrics}")

    # 2. 新闻级打分分布 & 与词典弱标签对比
    news_df = cf.read_news()
    news_emb = np.load(cf.CACHE_DIR / "news_embeddings.npy", mmap_mode="r")
    scores = {}
    for name, d in [("proto25", d_old), ("syn128", d_syn), ("syn8", d_syn8), ("syn1_global", d_syn1)]:
        out = np.empty(news_emb.shape[0], dtype=np.float32)
        for s in range(0, news_emb.shape[0], 25000):
            out[s : s + 25000] = cf.compute_total_interpretation(np.asarray(news_emb[s : s + 25000], dtype=np.float32), d, scoring="argmax_pair")
        scores[name] = out

    wl = None
    lex_net = None
    if has_lex:
        files = sorted(cf.PROCESSED_DATA_DIR.glob("*.csv"))
        tdfs = [pd.read_csv(f, usecols=["title", "content", "time", "related_code"], dtype=str, keep_default_na=False) for f in files]
        tdf = pd.concat(tdfs, ignore_index=True)
        tdf["related_code"] = tdf["related_code"].str.strip()
        tdf = tdf[tdf["related_code"] != ""].reset_index(drop=True)
        tdf["date"] = pd.to_datetime(tdf["time"]).dt.normalize()
        tdf = tdf[(tdf["date"] >= cf.START_DATE) & (tdf["date"] <= cf.END_DATE)].reset_index(drop=True)
        texts_lex = clean_text_for_sentiment(tdf["title"], tdf["content"])
        lex_res = score_lexicon(texts_lex)
        wl = weak_labels(lex_res, threshold=2)
        lex_net = lex_res.net_score
        print(f"\n词典弱标签分布: +1={(wl == 1).sum()}, -1={(wl == -1).sum()}, 弃权={(wl == 0).sum()}")

    score_stats = {}
    print("\n=== 2. 真实新闻打分分布与词典弱标签对照 (N=220,544) ===")
    for name, sc in scores.items():
        info = {
            "mean": round(float(sc.mean()), 4),
            "std": round(float(sc.std()), 4),
            "median": round(float(np.median(sc)), 4),
            "q05": round(float(np.quantile(sc, 0.05)), 4),
            "q95": round(float(np.quantile(sc, 0.95)), 4),
            "pos_share": round(float((sc > 0).mean()), 4),
        }
        if wl is not None:
            m = wl != 0
            info.update({
                "weak_label_acc": round(float(((sc[m] > 0) == (wl[m] == 1)).mean()), 4),
                "pos_share_on_lex_neg": round(float((sc[wl == -1] > 0).mean()), 4),
                "pos_share_on_lex_pos": round(float((sc[wl == 1] > 0).mean()), 4),
                "mean_on_lex_pos": round(float(sc[wl == 1].mean()), 4),
                "mean_on_lex_neg": round(float(sc[wl == -1].mean()), 4),
                "pearson_lex_net": round(float(np.corrcoef(sc, lex_net)[0, 1]), 4),
            })
        score_stats[name] = info
        print(f"  {name:>11s}: {info}")

    score_corrs = {
        "proto25_vs_syn128": round(float(np.corrcoef(scores["proto25"], scores["syn128"])[0, 1]), 4),
        "proto25_vs_syn8": round(float(np.corrcoef(scores["proto25"], scores["syn8"])[0, 1]), 4),
        "proto25_vs_syn1_global": round(float(np.corrcoef(scores["proto25"], scores["syn1_global"])[0, 1]), 4),
        "syn128_vs_syn1_global": round(float(np.corrcoef(scores["syn128"], scores["syn1_global"])[0, 1]), 4),
    }
    print(f"  得分相关系数: {score_corrs}")

    # 3. 主题匹配分布
    pos_p, neg_p = d_syn[:128], d_syn[128:]
    best_counts = np.zeros(128, dtype=np.int64)
    for s in range(0, news_emb.shape[0], 25000):
        e = np.asarray(news_emb[s : s + 25000], dtype=np.float32)
        bp = np.argmax(np.maximum(e @ pos_p.T, e @ neg_p.T), axis=1)
        best_counts += np.bincount(bp, minlength=128)
    t_ser = pd.Series(best_counts, index=pos_df["topic"]).groupby(level=0).sum().sort_values(ascending=False)
    topic_match_share = (t_ser / t_ser.sum()).round(4).to_dict()
    print(f"\n=== 3. syn128 在真实新闻上的主题匹配占比 ===\n  {topic_match_share}")

    # 4. 多口径收益检验（隔夜即时定价 / 日内消化 / T+1开盘->T+2/6/11开盘）
    open_p = pd.read_csv(cf.CACHE_DIR / "prices_all_a_qfq_open.csv", index_col=0, parse_dates=True)
    open_p.index = pd.DatetimeIndex(open_p.index).normalize()
    open_p.columns = [str(c).zfill(6) for c in open_p.columns]
    open_p = open_p.where(open_p > 0)

    close_p = pd.read_csv(cf.CACHE_DIR / "prices_all_a_qfq.csv", index_col=0, parse_dates=True)
    close_p.index = pd.DatetimeIndex(close_p.index).normalize()
    close_p.columns = [str(c).zfill(6) for c in close_p.columns]
    close_p = close_p.where(close_p > 0)

    td = open_p.index
    sig_dates = td[(td >= cf.START_DATE) & (td <= cf.END_DATE)]
    codes = open_p.columns.tolist()
    sig_d = cf.assign_signal_dates(news_df["time"], td)

    work = pd.DataFrame({"Stkcd": news_df["related_code"].to_numpy(), "signal_date": sig_d.to_numpy()})
    for k, v in scores.items():
        work[k] = v
    work = work[
        work["signal_date"].notna()
        & (work["signal_date"] >= sig_dates[0])
        & (work["signal_date"] <= sig_dates[-1])
        & work["Stkcd"].isin(set(codes))
    ].copy()
    work["cnt"] = 1.0

    cnt_raw, _ = make_ema_mat(work, "cnt", codes, sig_dates, cf.EMA_DECAY, cf.EMA_GAIN)
    active = pd.DataFrame(cnt_raw.T).rolling(5, min_periods=1).sum().T.to_numpy() > 0
    has_news = cnt_raw > 0
    all_mask = np.isfinite(open_p.reindex(sig_dates).to_numpy().T)

    rets = {
        "overnight(C_prev->O_D)": (open_p / close_p.shift(1) - 1.0).reindex(sig_dates).to_numpy().T,
        "intraday(O_D->C_D)": (close_p / open_p - 1.0).reindex(sig_dates).to_numpy().T,
        "O_1D(O_D->O_D+1)": (open_p.shift(-1) / open_p - 1.0).reindex(sig_dates).to_numpy().T,
        "O_5D(O_D->O_D+5)": (open_p.shift(-5) / open_p - 1.0).reindex(sig_dates).to_numpy().T,
        "O_10D(O_D->O_D+10)": (open_p.shift(-10) / open_p - 1.0).reindex(sig_dates).to_numpy().T,
    }
    lags = {
        "overnight(C_prev->O_D)": 1,
        "intraday(O_D->C_D)": 1,
        "O_1D(O_D->O_D+1)": 1,
        "O_5D(O_D->O_D+5)": 5,
        "O_10D(O_D->O_D+10)": 10,
    }

    eval_results = {"event_day_raw": {}, "active_ema": {}, "all_universe_ema": {}}
    rows = []

    print("\n=== 4A. 事件日即时定价拆解（当日有新闻 cnt>0，当日原始得分之和）===")
    for fname in ["proto25", "syn128", "syn8", "syn1_global"]:
        raw_m, ema_m = make_ema_mat(work, fname, codes, sig_dates, cf.EMA_DECAY, cf.EMA_GAIN)
        eval_results["event_day_raw"][fname] = {}
        eval_results["active_ema"][fname] = {}
        eval_results["all_universe_ema"][fname] = {}
        parts = []
        for rname in ["overnight(C_prev->O_D)", "intraday(O_D->C_D)", "O_1D(O_D->O_D+1)", "O_5D(O_D->O_D+5)", "O_10D(O_D->O_D+10)"]:
            r = eval_mat(raw_m, rets[rname], has_news, lag=lags[rname], min_n=30)
            eval_results["event_day_raw"][fname][rname] = r
            parts.append(f"{rname.split('(')[0]}: IC={r['IC_mean']:+.5f}(t={r['t_NW']:+.2f}, sp={r['Q5_minus_Q1_bps']:+.1f}bp)")
            rows.append({"panel": "event_day_raw", "factor": fname, "horizon": rname, **{k: v for k, v in r.items() if k != "Q_bps"}})
        print(f"  {fname:>11s} | " + " | ".join(parts))

        for rname in ["O_1D(O_D->O_D+1)", "O_5D(O_D->O_D+5)", "O_10D(O_D->O_D+10)"]:
            ra = eval_mat(ema_m, rets[rname], active, lag=lags[rname], min_n=50)
            eval_results["active_ema"][fname][rname] = ra
            rows.append({"panel": "active_ema", "factor": fname, "horizon": rname, **{k: v for k, v in ra.items() if k != "Q_bps"}})
            rf = eval_mat(ema_m, rets[rname], all_mask, lag=lags[rname], min_n=50)
            eval_results["all_universe_ema"][fname][rname] = rf
            rows.append({"panel": "all_universe_ema", "factor": fname, "horizon": rname, **{k: v for k, v in rf.items() if k != "Q_bps"}})

    # 关注度反转参照 NAR_8
    logc = np.log1p(cnt_raw)
    nar_ema = np.zeros_like(logc)
    nar_ema[:, 0] = 0.2 * logc[:, 0]
    for t in range(1, logc.shape[1]):
        nar_ema[:, t] = 0.8 * nar_ema[:, t - 1] + 0.2 * logc[:, t]
    nar_ema = -nar_ema
    eval_results["active_ema"]["NAR_8_ref"] = {}
    for rname in ["O_1D(O_D->O_D+1)", "O_5D(O_D->O_D+5)", "O_10D(O_D->O_D+10)"]:
        ra = eval_mat(nar_ema, rets[rname], active, lag=lags[rname], min_n=50)
        eval_results["active_ema"]["NAR_8_ref"][rname] = ra
        rows.append({"panel": "active_ema", "factor": "NAR_8_ref", "horizon": rname, **{k: v for k, v in ra.items() if k != "Q_bps"}})

    print("\n=== 4B. 活跃池（过去5日有新闻）EMA(0.31, 0.9) 开盘价口径 ===")
    for fname in ["proto25", "syn128", "syn8", "syn1_global", "NAR_8_ref"]:
        parts = [f"{rn.split('(')[0]}: IC={eval_results['active_ema'][fname][rn]['IC_mean']:+.5f}(t={eval_results['active_ema'][fname][rn]['t_NW']:+.2f}, sp={eval_results['active_ema'][fname][rn]['Q5_minus_Q1_bps']:+.1f}bp)" for rn in ["O_1D(O_D->O_D+1)", "O_5D(O_D->O_D+5)", "O_10D(O_D->O_D+10)"]]
        print(f"  {fname:>11s} | " + " | ".join(parts))

    print("\n=== 4C. 全 A 股池（含无新闻股票补 0）EMA(0.31, 0.9) 开盘价口径 ===")
    for fname in ["proto25", "syn128", "syn8", "syn1_global"]:
        parts = [f"{rn.split('(')[0]}: IC={eval_results['all_universe_ema'][fname][rn]['IC_mean']:+.5f}(t={eval_results['all_universe_ema'][fname][rn]['t_NW']:+.2f}, sp={eval_results['all_universe_ema'][fname][rn]['Q5_minus_Q1_bps']:+.1f}bp)" for rn in ["O_1D(O_D->O_D+1)", "O_5D(O_D->O_D+5)", "O_10D(O_D->O_D+10)"]]
        print(f"  {fname:>11s} | " + " | ".join(parts))

    # 额外检查：syn128 事件日得分与当日词典弱标签得分对比
    if wl is not None:
        raw_syn_all = np.empty(news_emb.shape[0], dtype=np.float64)
        work_wl = pd.DataFrame({"Stkcd": tdf["related_code"].to_numpy(), "signal_date": cf.assign_signal_dates(tdf["time"], td).to_numpy(), "lex_net": lex_net})
        work_wl = work_wl[work_wl["signal_date"].notna() & (work_wl["signal_date"] >= sig_dates[0]) & (work_wl["signal_date"] <= sig_dates[-1]) & work_wl["Stkcd"].isin(set(codes))]
        lex_raw, _ = make_ema_mat(work_wl, "lex_net", codes, sig_dates, cf.EMA_DECAY, cf.EMA_GAIN)
        parts_lex = []
        eval_results["event_day_raw"]["lex_net_ref"] = {}
        for rname in ["overnight(C_prev->O_D)", "intraday(O_D->C_D)", "O_1D(O_D->O_D+1)"]:
            rl = eval_mat(lex_raw, rets[rname], has_news, lag=lags[rname], min_n=30)
            eval_results["event_day_raw"]["lex_net_ref"][rname] = rl
            parts_lex.append(f"{rname.split('(')[0]}: IC={rl['IC_mean']:+.5f}(t={rl['t_NW']:+.2f}, sp={rl['Q5_minus_Q1_bps']:+.1f}bp)")
        print("\n=== 4D. 参考：词典净分事件日即时定价 ===")
        print(f"  {'lex_net_ref':>11s} | " + " | ".join(parts_lex))

    full_out = {
        "geometry": geometry,
        "umap_compare": umap_metrics,
        "score_stats": score_stats,
        "score_corrs": score_corrs,
        "syn128_topic_match_share": topic_match_share,
        "evaluations": eval_results,
    }
    with open(OUT_DIR / "benchmark_comparison.json", "w", encoding="utf-8") as f:
        json.dump(full_out, f, ensure_ascii=False, indent=2)
    pd.DataFrame(rows).to_csv(OUT_DIR / "benchmark_comparison_summary.csv", index=False, encoding="utf-8-sig")
    print(f"\n对比结果已保存到：{OUT_DIR}")


if __name__ == "__main__":
    main()

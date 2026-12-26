"""2025 全年真实财联社新闻（42,303 条）上的完整端到端对照实验：
BGE-small-zh-v1.5 vs Jina-embeddings-v3 [classification]
× {proto25, macro_syn128 (原 synthetic_data), ashare_syn128 (非镜像 A股电报)}
× {argmax 配对方向轴投影, 全局正负质心差, NEOS L2 逻辑回归}

运行：
  1. HF_HUB_OFFLINE=1 E:/miniconda/envs/cyh_causallab/python.exe src/eval_jina_2025.py encode
  2. E:/python/python.exe src/eval_jina_2025.py analyze
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import calculate_factor as cf

CACHE_EXP = PROJECT_ROOT / "data" / "cache" / "jina_exp"
OUT_DIR = PROJECT_ROOT / "data" / "comparison" / "jina_vs_bge"


def load_news_all():
    files = sorted(cf.PROCESSED_DATA_DIR.glob("*.csv"))
    dfs = [
        pd.read_csv(f, usecols=["title", "content", "time", "related_code"], dtype=str, keep_default_na=False)
        for f in files
    ]
    df = pd.concat(dfs, ignore_index=True)
    df["related_code"] = df["related_code"].str.strip()
    df = df[df["related_code"] != ""].reset_index(drop=True)
    df["date"] = pd.to_datetime(df["time"]).dt.normalize()
    df = df[(df["date"] >= cf.START_DATE) & (df["date"] <= cf.END_DATE)].reset_index(drop=True)
    return df


def run_encode():
    import torch
    from transformers import AutoModel, PreTrainedModel

    PreTrainedModel.all_tied_weights_keys = {}
    CACHE_EXP.mkdir(parents=True, exist_ok=True)

    df = load_news_all()
    idx_2025 = np.where(df["date"].dt.year.to_numpy() == 2025)[0]
    texts = df["content"].iloc[idx_2025].tolist()
    print(f"2025 real CLS news: {len(texts)} articles (from {df['date'].iloc[idx_2025].min().date()} to {df['date'].iloc[idx_2025].max().date()})")

    # Sort by length to minimize padding overhead inside batches
    order = np.argsort([len(t) for t in texts])
    sorted_texts = [texts[i] for i in order]

    jina_snaps = sorted((Path.home() / ".cache" / "huggingface" / "hub" / "models--jinaai--jina-embeddings-v3" / "snapshots").iterdir())
    xlm_snaps = sorted((Path.home() / ".cache" / "huggingface" / "hub" / "models--jinaai--xlm-roberta-flash-implementation" / "snapshots").iterdir())
    sys.path.insert(0, str(xlm_snaps[-1]))

    mod = AutoModel.from_pretrained(
        str(jina_snaps[-1]),
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.float16,
    ).to("cuda").eval()

    chunk = 2048
    out_sorted = np.empty((len(texts), 1024), dtype=np.float16)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(sorted_texts), chunk):
            e = min(s + chunk, len(sorted_texts))
            emb = mod.encode(sorted_texts[s:e], task="classification", batch_size=64, max_length=512)
            emb = np.asarray(emb, dtype=np.float32)
            emb /= np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8, None)
            out_sorted[s:e] = emb.astype(np.float16)
            if (e % 8192 == 0) or (e == len(sorted_texts)):
                el = time.time() - t0
                print(f"  encoded {e}/{len(sorted_texts)} ({e / el:.1f} docs/s, elapsed {el:.1f}s)", flush=True)

    # Restore original row order
    out = np.empty_like(out_sorted)
    out[order] = out_sorted
    np.save(CACHE_EXP / "news_2025_jina_cls.npy", out)
    np.save(CACHE_EXP / "news_2025_idx.npy", idx_2025)
    print(f"Saved {CACHE_EXP / 'news_2025_jina_cls.npy'} shape={out.shape} in {time.time() - t0:.1f}s")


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


def run_analyze():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dm_src = Path(r"C:\Users\80909\.gemini\antigravity\brain\d81a94ef-07e5-49d1-a968-8777b6a27d08\scratch\2026-DataMining\src")
    sys.path.append(str(dm_src))
    from sentiment import clean_text_for_sentiment, score_lexicon, weak_labels

    df_all = load_news_all()
    idx_2025 = np.load(CACHE_EXP / "news_2025_idx.npy")
    df = df_all.iloc[idx_2025].reset_index(drop=True)

    emb_bge = np.asarray(np.load(cf.CACHE_DIR / "news_embeddings.npy", mmap_mode="r")[idx_2025], dtype=np.float32)
    emb_jina = np.asarray(np.load(CACHE_EXP / "news_2025_jina_cls.npy"), dtype=np.float32)

    lex_res = score_lexicon(clean_text_for_sentiment(df["title"], df["content"]))
    wl = weak_labels(lex_res, threshold=2)
    lex_net = lex_res.net_score
    m_wl = wl != 0
    print(f"2025 news: {len(df)}, weak labels: +1={(wl==1).sum()}, -1={(wl==-1).sum()}, abstain={(wl==0).sum()}")

    # Prices & return matrices on 2025 trading days
    open_p = pd.read_csv(cf.CACHE_DIR / "prices_all_a_qfq_open.csv", index_col=0, parse_dates=True)
    open_p.index = pd.DatetimeIndex(open_p.index).normalize()
    open_p.columns = [str(c).zfill(6) for c in open_p.columns]
    open_p = open_p.where(open_p > 0)
    close_p = pd.read_csv(cf.CACHE_DIR / "prices_all_a_qfq.csv", index_col=0, parse_dates=True)
    close_p.index = pd.DatetimeIndex(close_p.index).normalize()
    close_p.columns = [str(c).zfill(6) for c in close_p.columns]
    close_p = close_p.where(close_p > 0)

    td = open_p.index
    sig_dates = td[(td >= "2025-01-01") & (td <= "2025-12-31")]
    codes = open_p.columns.tolist()
    code_set = set(codes)
    sig_d = cf.assign_signal_dates(df["time"], td)
    in_ev = sig_d.notna() & (sig_d >= sig_dates[0]) & (sig_d <= sig_dates[-1]) & df["related_code"].isin(code_set)
    ev_idx = np.where(in_ev.to_numpy())[0]
    base_df = pd.DataFrame({"Stkcd": df["related_code"].to_numpy()[ev_idx], "signal_date": sig_d.to_numpy()[ev_idx]})
    cnt_m = (
        base_df.assign(c=1.0)
        .groupby(["Stkcd", "signal_date"])["c"].sum()
        .unstack("signal_date")
        .reindex(index=codes, columns=sig_dates)
        .fillna(0.0)
        .to_numpy()
    )
    has_news = cnt_m > 0
    active = pd.DataFrame(cnt_m.T).rolling(5, min_periods=1).sum().T.to_numpy() > 0

    rets = {
        "ON": (open_p / close_p.shift(1) - 1.0).reindex(sig_dates).to_numpy().T,
        "ID": (close_p / open_p - 1.0).reindex(sig_dates).to_numpy().T,
        "O1D": (open_p.shift(-1) / open_p - 1.0).reindex(sig_dates).to_numpy().T,
        "O5D": (open_p.shift(-5) / open_p - 1.0).reindex(sig_dates).to_numpy().T,
        "O10D": (open_p.shift(-10) / open_p - 1.0).reindex(sig_dates).to_numpy().T,
    }
    lags = {"ON": 1, "ID": 1, "O1D": 1, "O5D": 5, "O10D": 10}

    def eval_mat(m, rmat, mask, lag=1, min_n=30):
        ics, sps = [], []
        for t in range(m.shape[1]):
            a = mask[:, t] & np.isfinite(m[:, t]) & np.isfinite(rmat[:, t])
            n = int(a.sum())
            if n < min_n:
                continue
            x, y = m[a, t], rmat[a, t]
            if np.std(x) == 0 or np.std(y) == 0:
                continue
            rx, ry = rankdata(x), rankdata(y)
            ic = float(np.corrcoef(rx, ry)[0, 1])
            if np.isfinite(ic):
                ics.append(ic)
                ro = rankdata(x, method="ordinal")
                q = np.minimum(np.floor((ro - 1) * 5 / n).astype(int), 4)
                sps.append((y[q == 4].mean() - y[q == 0].mean()) * 1e4)
        ics_arr = np.asarray(ics)
        return float(ics_arr.mean()), nw_tstat(ics_arr, lag), float(np.mean(sps))

    def eval_config(label, sc, model_name, bm_name, method_name, threshold=0.0):
        # Weak label metrics
        y_true = (wl[m_wl] == 1).astype(int)
        y_pred = (sc[m_wl] > threshold).astype(int)
        acc = float(accuracy_score(y_true, y_pred))
        f1 = float(f1_score(y_true, y_pred, average="macro"))
        auc = float(roc_auc_score(y_true, sc[m_wl]))
        n2p = float((sc[wl == -1] > threshold).mean())
        p2p = float((sc[wl == 1] > threshold).mean())
        r_lex = float(np.corrcoef(sc, lex_net)[0, 1])

        # Event-day raw sum
        raw_m = (
            base_df.assign(v=sc[ev_idx])
            .groupby(["Stkcd", "signal_date"])["v"].sum()
            .unstack("signal_date")
            .reindex(index=codes, columns=sig_dates)
            .fillna(0.0)
            .to_numpy()
        )
        # EMA(0.31, 0.9) active pool
        ema_m = np.zeros_like(raw_m)
        ema_m[:, 0] = 0.9 * raw_m[:, 0]
        for t in range(1, raw_m.shape[1]):
            ema_m[:, t] = 0.31 * ema_m[:, t - 1] + 0.9 * raw_m[:, t]

        ic_on, t_on, sp_on = eval_mat(raw_m, rets["ON"], has_news, lag=1, min_n=20)
        ic_id, t_id, sp_id = eval_mat(raw_m, rets["ID"], has_news, lag=1, min_n=20)
        ic_e1, t_e1, sp_e1 = eval_mat(raw_m, rets["O1D"], has_news, lag=1, min_n=20)
        ic_e5, t_e5, sp_e5 = eval_mat(raw_m, rets["O5D"], has_news, lag=5, min_n=20)
        ic_a1, t_a1, sp_a1 = eval_mat(ema_m, rets["O1D"], active, lag=1, min_n=50)
        ic_a5, t_a5, sp_a5 = eval_mat(ema_m, rets["O5D"], active, lag=5, min_n=50)
        ic_a10, t_a10, sp_a10 = eval_mat(ema_m, rets["O10D"], active, lag=10, min_n=50)

        row = {
            "label": label, "model": model_name, "benchmark": bm_name, "method": method_name,
            "pos_share": round(float((sc > threshold).mean()), 4),
            "wl_acc": round(acc, 4), "wl_macro_f1": round(f1, 4), "wl_auc": round(auc, 4),
            "neg_as_pos": round(n2p, 4), "pos_as_pos": round(p2p, 4), "r_lex_net": round(r_lex, 4),
            "ON_IC": round(ic_on, 4), "ON_tNW": round(t_on, 2), "ON_sp_bps": round(sp_on, 1),
            "ID_IC": round(ic_id, 4), "ID_tNW": round(t_id, 2), "ID_sp_bps": round(sp_id, 1),
            "ev_O1D_IC": round(ic_e1, 4), "ev_O1D_tNW": round(t_e1, 2), "ev_O1D_sp_bps": round(sp_e1, 1),
            "ev_O5D_IC": round(ic_e5, 4), "ev_O5D_sp_bps": round(sp_e5, 1),
            "act_O1D_IC": round(ic_a1, 4), "act_O1D_tNW": round(t_a1, 2), "act_O1D_sp_bps": round(sp_a1, 1),
            "act_O5D_IC": round(ic_a5, 4), "act_O5D_tNW": round(t_a5, 2), "act_O5D_sp_bps": round(sp_a5, 1),
            "act_O10D_IC": round(ic_a10, 4), "act_O10D_tNW": round(t_a10, 2), "act_O10D_sp_bps": round(sp_a10, 1),
        }
        print(
            f"{label:34s} | acc={acc:.4f} F1={f1:.4f} AUC={auc:.4f} N->P={n2p:.3f} r={r_lex:.3f} | "
            f"ON={ic_on:+.4f}({sp_on:+.0f}bp) ev1D={ic_e1:+.4f}({sp_e1:+.0f}bp) | act1D={ic_a1:+.4f}(t={t_a1:+.2f}) act5D={ic_a5:+.4f}(t={t_a5:+.2f})"
        )
        return row

    rows = []
    # 1. BGE configs
    for bm in ["proto25", "macro_syn128", "ashare_syn128"]:
        d = np.load(CACHE_EXP / f"bge_{bm}.npy")
        n = d.shape[0] // 2
        y = np.array([1] * n + [0] * n)
        if bm != "ashare_syn128":
            sc_arg = cf.compute_total_interpretation(emb_bge, d, scoring="argmax_pair")
            rows.append(eval_config(f"BGE | {bm} | argmax", sc_arg, "BGE", bm, "argmax"))
        gp = d[:n].mean(0) - d[n:].mean(0); gp /= np.linalg.norm(gp)
        rows.append(eval_config(f"BGE | {bm} | global_diff", emb_bge @ gp, "BGE", bm, "global_diff"))
        lr = LogisticRegression(C=10.0, max_iter=1000).fit(d, y)
        rows.append(eval_config(f"BGE | {bm} | LR(C=10)", lr.decision_function(emb_bge), "BGE", bm, "LR_C10"))

    # 2. Jina-v3 [classification] configs
    for bm in ["proto25", "macro_syn128", "ashare_syn128"]:
        d = np.load(CACHE_EXP / f"jina_classification_{bm}.npy")
        n = d.shape[0] // 2
        y = np.array([1] * n + [0] * n)
        if bm != "ashare_syn128":
            sc_arg = cf.compute_total_interpretation(emb_jina, d, scoring="argmax_pair")
            rows.append(eval_config(f"Jina-cls | {bm} | argmax", sc_arg, "Jina-v3-cls", bm, "argmax"))
        gp = d[:n].mean(0) - d[n:].mean(0); gp /= np.linalg.norm(gp)
        rows.append(eval_config(f"Jina-cls | {bm} | global_diff", emb_jina @ gp, "Jina-v3-cls", bm, "global_diff"))
        for C in [1.0, 10.0]:
            lr = LogisticRegression(C=C, max_iter=1000).fit(d, y)
            rows.append(eval_config(f"Jina-cls | {bm} | LR(C={C:g})", lr.decision_function(emb_jina), "Jina-v3-cls", bm, f"LR_C{C:g}"))

    # 3. Reference: Lexicon & Attention NAR_8 on exact same 2025 trading days!
    rows.append(eval_config("REF | lexicon_net_score", lex_net, "REF", "lexicon", "rule"))
    # NAR_8
    logc = np.log1p(cnt_m)
    nar8 = np.zeros_like(logc)
    nar8[:, 0] = 0.2 * logc[:, 0]
    for t in range(1, logc.shape[1]):
        nar8[:, t] = 0.8 * nar8[:, t - 1] + 0.2 * logc[:, t]
    nar8 = -nar8
    na1, nt1, ns1 = eval_mat(nar8, rets["O1D"], active, lag=1, min_n=50)
    na5, nt5, ns5 = eval_mat(nar8, rets["O5D"], active, lag=5, min_n=50)
    na10, nt10, ns10 = eval_mat(nar8, rets["O10D"], active, lag=10, min_n=50)
    print(f"{'REF | NAR_8 (attention reversal)':34s} | act1D={na1:+.4f}(t={nt1:+.2f}, sp={ns1:+.1f}bp) act5D={na5:+.4f}(t={nt5:+.2f}, sp={ns5:+.1f}bp) act10D={na10:+.4f}(t={nt10:+.2f}, sp={ns10:+.1f}bp)")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "real_news_2025_eval.csv", index=False, encoding="utf-8-sig")
    with open(OUT_DIR / "real_news_2025_nar_ref.json", "w", encoding="utf-8") as f:
        json.dump({
            "window": "2025-01-01~2025-12-31",
            "n_news": int(len(df)),
            "act_O1D": {"IC": round(na1, 4), "tNW": round(nt1, 2), "sp_bps": round(ns1, 1)},
            "act_O5D": {"IC": round(na5, 4), "tNW": round(nt5, 2), "sp_bps": round(ns5, 1)},
            "act_O10D": {"IC": round(na10, 4), "tNW": round(nt10, 2), "sp_bps": round(ns10, 1)},
        }, f, indent=2)

    # 4. Also print score distribution comparison chart (BGE vs Jina-v3 on 2025 weak pos/neg real news!)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # Prepare 4 representative scorers
    d_bge_p = np.load(CACHE_EXP / "bge_proto25.npy")
    d_bge_m = np.load(CACHE_EXP / "bge_macro_syn128.npy")
    d_jin_m = np.load(CACHE_EXP / "jina_classification_macro_syn128.npy")
    d_jin_a = np.load(CACHE_EXP / "jina_classification_ashare_syn128.npy")
    y25 = np.array([1]*25 + [0]*25)
    y128 = np.array([1]*128 + [0]*128)
    s_plots = [
        ("旧版 BGE + proto25 (argmax)", cf.compute_total_interpretation(emb_bge, d_bge_p, scoring="argmax_pair")),
        ("原版 BGE + macro_syn128 (argmax)", cf.compute_total_interpretation(emb_bge, d_bge_m, scoring="argmax_pair")),
        ("修复1: Jina-v3 + macro_syn128 (LR)", LogisticRegression(C=10.0, max_iter=1000).fit(d_jin_m, y128).decision_function(emb_jina)),
        ("修复2: Jina-v3 + ashare_syn128 (LR)", LogisticRegression(C=10.0, max_iter=1000).fit(d_jin_a, y128).decision_function(emb_jina)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), facecolor="#F5F0E6")
    for ax, (title, sc) in zip(axes.flat, s_plots):
        ax.set_facecolor("#FBF8F1")
        p_vals, n_vals = sc[wl == 1], sc[wl == -1]
        auc_v = roc_auc_score((wl[m_wl] == 1).astype(int), sc[m_wl])
        acc_v = accuracy_score((wl[m_wl] == 1).astype(int), (sc[m_wl] > 0).astype(int))
        lo, hi = np.quantile(np.concatenate([p_vals, n_vals]), [0.005, 0.995])
        bins = np.linspace(lo, hi, 55)
        ax.hist(n_vals, bins=bins, density=True, alpha=0.58, color="#D93B30", label=f"词典弱负面 (n={len(n_vals):,})")
        ax.hist(p_vals, bins=bins, density=True, alpha=0.58, color="#5B9A3A", label=f"词典弱正面 (n={len(p_vals):,})")
        ax.axvline(0.0, color="#22231F", linestyle="--", lw=1.1, label="判定阈值 0")
        ax.set_title(f"{title}\n弱标签一致率={acc_v:.1%} | ROC-AUC={auc_v:.4f}", fontsize=11, fontweight="bold", color="#22231F")
        ax.set_ylabel("密度", fontsize=9, color="#55524B")
        ax.grid(alpha=0.22, color="#B7B0A1", linestyle="--")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(frameon=False, fontsize=8.3, loc="upper left")
    fig.suptitle("2025 全年真实财联社电报：正负面新闻得分分布分离度对比（零样本，未用任何真实标签训练）", fontsize=13, fontweight="bold", color="#22231F", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_DIR / "real_news_2025_score_separation.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"\nSaved {OUT_DIR / 'real_news_2025_eval.csv'} and real_news_2025_score_separation.png")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "encode"
    if mode == "encode":
        run_encode()
    elif mode == "analyze":
        run_analyze()
    else:
        raise SystemExit("Use encode or analyze")

"""头对头对比：先匹配单对（argmax） / 最近邻极值差（max_diff） vs 平均距离差（mean_diff / global_diff） vs NEOS 逻辑回归（LR）。

同时在两个样本范围上做公平对照：
  1. 2022–2026 全样本（220,544 条真实财联社新闻，BGE-small-zh-v1.5，T+1 开盘价口径）
  2. 2025 全年（42,303 条真实财联社新闻，Jina-embeddings-v3 [classification]，T+1 开盘价口径）

说明：
  - 数学上 mean_cos_pos - mean_cos_neg == x @ (mean(P) - mean(N))，
    脚本会同时打印二者相关系数验证等价性。
  - 对于无严格镜像关系的 ashare_syn128，除 mean_diff / LR 外，额外测试
    max_cos_pos - max_cos_neg（非配对版的“先匹配最近正/负再打分”）。

运行：E:/python/python.exe src/compare_scoring_methods.py
输出：data/comparison/scoring_methods/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import calculate_factor as cf

dm_src = Path(r"C:\Users\80909\.gemini\antigravity\brain\d81a94ef-07e5-49d1-a968-8777b6a27d08\scratch\2026-DataMining\src")
sys.path.append(str(dm_src))
from sentiment import clean_text_for_sentiment, score_lexicon, weak_labels

CACHE_EXP = PROJECT_ROOT / "data" / "cache" / "jina_exp"
OUT_DIR = PROJECT_ROOT / "data" / "comparison" / "scoring_methods"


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


def score_argmax_pair(news_emb: np.ndarray, dict_emb: np.ndarray) -> np.ndarray:
    """原方法：先匹配最近的一对，再向该对归一化方向轴投影。"""
    out = np.empty(news_emb.shape[0], dtype=np.float32)
    for s in range(0, news_emb.shape[0], 30000):
        e = np.asarray(news_emb[s : s + 30000], dtype=np.float32)
        out[s : s + 30000] = cf.compute_total_interpretation(e, dict_emb, scoring="argmax_pair")
    return out


def score_mean_distance(news_emb: np.ndarray, dict_emb: np.ndarray) -> np.ndarray:
    """平均距离差：mean_i cos(x, p_i) - mean_j cos(x, n_j) = x @ (mean(P) - mean(N))。"""
    n = dict_emb.shape[0] // 2
    axis = (dict_emb[:n].mean(axis=0) - dict_emb[n:].mean(axis=0)).astype(np.float32)
    out = np.empty(news_emb.shape[0], dtype=np.float32)
    for s in range(0, news_emb.shape[0], 50000):
        e = np.asarray(news_emb[s : s + 50000], dtype=np.float32)
        out[s : s + 50000] = e @ axis
    return out


def score_max_match_diff(news_emb: np.ndarray, dict_emb: np.ndarray) -> np.ndarray:
    """非配对最近匹配：max_i cos(x, p_i) - max_j cos(x, n_j)。"""
    n = dict_emb.shape[0] // 2
    pos, neg = dict_emb[:n], dict_emb[n:]
    out = np.empty(news_emb.shape[0], dtype=np.float32)
    for s in range(0, news_emb.shape[0], 30000):
        e = np.asarray(news_emb[s : s + 30000], dtype=np.float32)
        out[s : s + 30000] = (e @ pos.T).max(axis=1) - (e @ neg.T).max(axis=1)
    return out


def score_lr(news_emb: np.ndarray, dict_emb: np.ndarray, C: float = 1.0) -> np.ndarray:
    """NEOS 方法：在基准嵌入上训练 L2 正则化逻辑回归并输出 decision_function。"""
    n = dict_emb.shape[0] // 2
    y = np.array([1] * n + [0] * n)
    clf = LogisticRegression(C=C, max_iter=1000).fit(dict_emb, y)
    w = clf.coef_[0].astype(np.float32)
    b = float(clf.intercept_[0])
    out = np.empty(news_emb.shape[0], dtype=np.float32)
    for s in range(0, news_emb.shape[0], 50000):
        e = np.asarray(news_emb[s : s + 50000], dtype=np.float32)
        out[s : s + 50000] = (e @ w + b).astype(np.float32)
    return out


def eval_mat(m: np.ndarray, rmat: np.ndarray, mask: np.ndarray, lag: int, min_n: int):
    ics, sps = [], []
    for t in range(m.shape[1]):
        a = mask[:, t] & np.isfinite(m[:, t]) & np.isfinite(rmat[:, t])
        n = int(a.sum())
        if n < min_n:
            continue
        x, y = m[a, t], rmat[a, t]
        if np.std(x) == 0 or np.std(y) == 0:
            continue
        ic = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
        if np.isfinite(ic):
            ics.append(ic)
            ro = rankdata(x, method="ordinal")
            q = np.minimum(np.floor((ro - 1) * 5 / n).astype(int), 4)
            sps.append((y[q == 4].mean() - y[q == 0].mean()) * 1e4)
    arr = np.asarray(ics, dtype=float)
    return float(arr.mean()), nw_tstat(arr, lag), float(np.mean(sps)), len(arr)


def run_suite(suite_name, news_emb, dict_names, dict_map, wl, lex_net, m_wl, base_df, ev_idx, codes, sig_dates, has_news, active, all_mask, rets):
    print(f"\n{'=' * 95}")
    print(f"评测范围：{suite_name}（N={news_emb.shape[0]:,}，弱标签正={(wl==1).sum():,} / 负={(wl==-1).sum():,}）")
    print(f"{'=' * 95}")
    rows = []

    for bm in dict_names:
        d = dict_map[bm]
        # 验证 mean_cos_pos - mean_cos_neg 与 x @ (mean(P) - mean(N)) 严格等价
        n = d.shape[0] // 2
        e_chk = np.asarray(news_emb[:2000], dtype=np.float32)
        explicit = (e_chk @ d[:n].T).mean(axis=1) - (e_chk @ d[n:].T).mean(axis=1)
        fast = e_chk @ (d[:n].mean(axis=0) - d[n:].mean(axis=0)).astype(np.float32)
        max_eq_err = float(np.max(np.abs(explicit - fast)))
        assert max_eq_err < 1e-5, f"等价性校验失败：{max_eq_err}"

        methods = [
            ("mean_diff (平均距离差)", score_mean_distance),
            ("max_match (最近正负极值差)", score_max_match_diff),
            ("LR(C=1) (NEOS逻辑回归)", lambda ne, de: score_lr(ne, de, C=1.0)),
        ]
        if bm != "ashare_syn128":
            methods.insert(0, ("argmax_pair (先匹配单对)", score_argmax_pair))

        print(f"\n--- 基准：{bm}（{n} 对 / {2*n} 篇；平均距离等价校验误差={max_eq_err:.2e}）---")
        for mname, fn in methods:
            sc = fn(news_emb, d)
            yt = (wl[m_wl] == 1).astype(int)
            yp = (sc[m_wl] > 0).astype(int)
            acc = float(accuracy_score(yt, yp))
            f1 = float(f1_score(yt, yp, average="macro"))
            auc = float(roc_auc_score(yt, sc[m_wl]))
            n2p = float((sc[wl == -1] > 0).mean())
            p2p = float((sc[wl == 1] > 0).mean())
            r_lex = float(np.corrcoef(sc, lex_net)[0, 1])

            raw_m = (
                base_df.assign(v=sc[ev_idx])
                .groupby(["Stkcd", "signal_date"])["v"].sum()
                .unstack("signal_date")
                .reindex(index=codes, columns=sig_dates)
                .fillna(0.0)
                .to_numpy()
            )
            ema_m = np.zeros_like(raw_m)
            ema_m[:, 0] = 0.9 * raw_m[:, 0]
            for t in range(1, raw_m.shape[1]):
                ema_m[:, t] = 0.31 * ema_m[:, t - 1] + 0.9 * raw_m[:, t]

            ic_on, t_on, sp_on, _ = eval_mat(raw_m, rets["ON"], has_news, lag=1, min_n=20)
            ic_id, t_id, sp_id, _ = eval_mat(raw_m, rets["ID"], has_news, lag=1, min_n=20)
            ic_e1, t_e1, sp_e1, _ = eval_mat(raw_m, rets["O1D"], has_news, lag=1, min_n=20)
            ic_a1, t_a1, sp_a1, _ = eval_mat(ema_m, rets["O1D"], active, lag=1, min_n=50)
            ic_a5, t_a5, sp_a5, _ = eval_mat(ema_m, rets["O5D"], active, lag=5, min_n=50)
            ic_f1, t_f1, sp_f1, _ = eval_mat(ema_m, rets["O1D"], all_mask, lag=1, min_n=50)
            ic_f5, t_f5, sp_f5, _ = eval_mat(ema_m, rets["O5D"], all_mask, lag=5, min_n=50)

            row = {
                "suite": suite_name,
                "benchmark": bm,
                "method": mname.split(" ")[0],
                "method_label": mname,
                "pos_share": round(float((sc > 0).mean()), 4),
                "wl_acc": round(acc, 4),
                "wl_macro_f1": round(f1, 4),
                "wl_auc": round(auc, 4),
                "neg_as_pos": round(n2p, 4),
                "pos_as_pos": round(p2p, 4),
                "r_lex_net": round(r_lex, 4),
                "ON_IC": round(ic_on, 4),
                "ON_tNW": round(t_on, 2),
                "ON_sp_bps": round(sp_on, 1),
                "ID_IC": round(ic_id, 4),
                "ev_O1D_IC": round(ic_e1, 4),
                "ev_O1D_sp_bps": round(sp_e1, 1),
                "act_O1D_IC": round(ic_a1, 4),
                "act_O1D_tNW": round(t_a1, 2),
                "act_O5D_IC": round(ic_a5, 4),
                "act_O5D_tNW": round(t_a5, 2),
                "all_O1D_IC": round(ic_f1, 4),
                "all_O1D_tNW": round(t_f1, 2),
                "all_O5D_IC": round(ic_f5, 4),
                "all_O5D_tNW": round(t_f5, 2),
            }
            rows.append(row)
            print(
                f"  {mname:26s} | acc={acc:.4f} F1={f1:.4f} AUC={auc:.4f} N->P={n2p:.3f} r={r_lex:.3f} | "
                f"ON={ic_on:+.4f}({sp_on:+.1f}bp) ev1D={ic_e1:+.4f}({sp_e1:+.1f}bp) | "
                f"act1D={ic_a1:+.4f}(t={t_a1:+.2f}) act5D={ic_a5:+.4f}(t={t_a5:+.2f})"
            )
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 加载全部新闻
    files = sorted(cf.PROCESSED_DATA_DIR.glob("*.csv"))
    df_all = pd.concat(
        [pd.read_csv(f, usecols=["title", "content", "time", "related_code"], dtype=str, keep_default_na=False) for f in files],
        ignore_index=True,
    )
    df_all["related_code"] = df_all["related_code"].str.strip()
    df_all = df_all[df_all["related_code"] != ""].reset_index(drop=True)
    df_all["date"] = pd.to_datetime(df_all["time"]).dt.normalize()
    df_all = df_all[(df_all["date"] >= cf.START_DATE) & (df_all["date"] <= cf.END_DATE)].reset_index(drop=True)

    lex_res_all = score_lexicon(clean_text_for_sentiment(df_all["title"], df_all["content"]))
    wl_all = weak_labels(lex_res_all, threshold=2)
    lex_net_all = lex_res_all.net_score

    # 价格矩阵
    open_p = pd.read_csv(cf.CACHE_DIR / "prices_all_a_qfq_open.csv", index_col=0, parse_dates=True)
    open_p.index = pd.DatetimeIndex(open_p.index).normalize()
    open_p.columns = [str(c).zfill(6) for c in open_p.columns]
    open_p = open_p.where(open_p > 0)
    close_p = pd.read_csv(cf.CACHE_DIR / "prices_all_a_qfq.csv", index_col=0, parse_dates=True)
    close_p.index = pd.DatetimeIndex(close_p.index).normalize()
    close_p.columns = [str(c).zfill(6) for c in close_p.columns]
    close_p = close_p.where(close_p > 0)
    td = open_p.index
    codes = open_p.columns.tolist()
    code_set = set(codes)

    def prep_window(df_sub, d_start, d_end):
        sd = td[(td >= d_start) & (td <= d_end)]
        sig_d = cf.assign_signal_dates(df_sub["time"], td)
        in_ev = sig_d.notna() & (sig_d >= sd[0]) & (sig_d <= sd[-1]) & df_sub["related_code"].isin(code_set)
        ev_idx = np.where(in_ev.to_numpy())[0]
        base = pd.DataFrame({"Stkcd": df_sub["related_code"].to_numpy()[ev_idx], "signal_date": sig_d.to_numpy()[ev_idx]})
        cnt_m = (
            base.assign(c=1.0).groupby(["Stkcd", "signal_date"])["c"].sum()
            .unstack("signal_date").reindex(index=codes, columns=sd).fillna(0.0).to_numpy()
        )
        has_news = cnt_m > 0
        active = pd.DataFrame(cnt_m.T).rolling(5, min_periods=1).sum().T.to_numpy() > 0
        all_mask = np.isfinite(open_p.reindex(sd).to_numpy().T)
        rets = {
            "ON": (open_p / close_p.shift(1) - 1.0).reindex(sd).to_numpy().T,
            "ID": (close_p / open_p - 1.0).reindex(sd).to_numpy().T,
            "O1D": (open_p.shift(-1) / open_p - 1.0).reindex(sd).to_numpy().T,
            "O5D": (open_p.shift(-5) / open_p - 1.0).reindex(sd).to_numpy().T,
        }
        return base, ev_idx, sd, has_news, active, all_mask, rets

    # Suite 1: 2022-2026 全样本 (BGE)
    emb_bge = np.load(cf.CACHE_DIR / "news_embeddings.npy", mmap_mode="r")
    bge_dicts = {
        "proto25": np.load(CACHE_EXP / "bge_proto25.npy"),
        "macro_syn128": np.load(CACHE_EXP / "bge_macro_syn128.npy"),
        "ashare_syn128": np.load(CACHE_EXP / "bge_ashare_syn128.npy"),
    }
    base1, ev1, sd1, hn1, act1, am1, rets1 = prep_window(df_all, cf.START_DATE, cf.END_DATE)
    rows_all = run_suite(
        "full_2022_2026_BGE", emb_bge, ["proto25", "macro_syn128", "ashare_syn128"], bge_dicts,
        wl_all, lex_net_all, wl_all != 0, base1, ev1, codes, sd1, hn1, act1, am1, rets1
    )

    # Suite 2: 2025 全年 (Jina-v3 classification)
    idx_25 = np.load(CACHE_EXP / "news_2025_idx.npy")
    df_25 = df_all.iloc[idx_25].reset_index(drop=True)
    wl_25 = wl_all[idx_25]
    lex_25 = lex_net_all[idx_25]
    emb_jina = np.asarray(np.load(CACHE_EXP / "news_2025_jina_cls.npy"), dtype=np.float32)
    jina_dicts = {
        "proto25": np.load(CACHE_EXP / "jina_classification_proto25.npy"),
        "macro_syn128": np.load(CACHE_EXP / "jina_classification_macro_syn128.npy"),
        "ashare_syn128": np.load(CACHE_EXP / "jina_classification_ashare_syn128.npy"),
    }
    base2, ev2, sd2, hn2, act2, am2, rets2 = prep_window(df_25, "2025-01-01", "2025-12-31")
    rows_all.extend(run_suite(
        "year_2025_Jina_cls", emb_jina, ["proto25", "macro_syn128", "ashare_syn128"], jina_dicts,
        wl_25, lex_25, wl_25 != 0, base2, ev2, codes, sd2, hn2, act2, am2, rets2
    ))

    out_df = pd.DataFrame(rows_all)
    out_df.to_csv(OUT_DIR / "matching_vs_mean_comparison.csv", index=False, encoding="utf-8-sig")

    # 综合评分与最优选择（分别看 BGE 全样本 与 Jina-v3 2025）
    print(f"\n{'=' * 95}")
    print("综合对比（按语义分辨综合排名：wl_auc + wl_macro_f1 + ON_IC 归一化均值）")
    print(f"{'=' * 95}")
    winners = {}
    for suite in ["full_2022_2026_BGE", "year_2025_Jina_cls"]:
        sub = out_df[out_df["suite"] == suite].copy()
        for col in ["wl_auc", "wl_macro_f1", "ON_IC", "ON_sp_bps"]:
            rng = sub[col].max() - sub[col].min()
            sub[f"{col}_n"] = (sub[col] - sub[col].min()) / (rng if rng > 0 else 1.0)
        sub["composite_score"] = sub[["wl_auc_n", "wl_macro_f1_n", "ON_IC_n", "ON_sp_bps_n"]].mean(axis=1)
        sub = sub.sort_values("composite_score", ascending=False)
        print(f"\n[{suite}] Top 5:")
        print(sub[["benchmark", "method", "wl_acc", "wl_macro_f1", "wl_auc", "neg_as_pos", "ON_IC", "ON_sp_bps", "composite_score"]].head(5).to_string(index=False))
        best = sub.iloc[0]
        winners[suite] = best.to_dict()

    with open(OUT_DIR / "winners.json", "w", encoding="utf-8") as f:
        json.dump(winners, f, ensure_ascii=False, indent=2)
    print(f"\n已保存到：{OUT_DIR}")


if __name__ == "__main__":
    main()

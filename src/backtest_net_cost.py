"""统一实盘交易费率口径下的开盘价组合净收益回测（T+1 开盘建仓 -> T+2 / T+6 开盘换仓）。

交易成本口径（不含融券费）：
  - 交易佣金：买卖双边各 3 bps（0.03%）
  - 冲击滑点：买卖双边各 8 bps（0.08%）
  - 印花税（仅卖出方向单边征收：多头卖出 / 空头开空卖出）：
      * 2023-08-28 之前：10 bps（0.10%）
      * 2023-08-28 起：   5 bps（0.05%）
  - 单笔合计：
      * 买入（多头买入 / 空头买回平空）：11 bps（0.11%）
      * 卖出（多头卖出 / 空头卖出开空）：21 bps（2023-08-28 前）/ 16 bps（2023-08-28 起）
  - 一买一卖完整一轮（Round-Trip）：32 bps（2023-08-28 前）/ 27 bps（2023-08-28 起）

换手拆分（等权五分组，Q5 多头，Q1 空头）：
  - 对每个权重向量变更，分别计算新增权重（buy/open）与减少权重（sell/cover）：
      inc = sum_i max(w_cur,i - w_prev,i, 0)
      dec = sum_i max(w_prev,i - w_cur, 0)
  - 多头成本：c_buy(t) * inc_long + c_sell(t) * dec_long
  - 空头成本：c_sell(t) * inc_short（卖出开空） + c_buy(t) * dec_short（买回平空）
  - 多空净收益 = (r_long - r_short) - cost_long - cost_short
  - 多头净收益 = r_long - cost_long
  - 多头超额净收益 = (r_long - r_bench) - cost_long

运行：E:/python/python.exe src/backtest_net_cost.py
输出：data/comparison/net_cost_backtest/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import calculate_factor as cf

CACHE_EXP = PROJECT_ROOT / "data" / "cache" / "jina_exp"
OUT_DIR = PROJECT_ROOT / "data" / "comparison" / "net_cost_backtest"

STAMP_CUT_DATE = pd.Timestamp("2023-08-28")
COMM_BPS = 3.0
SLIP_BPS = 8.0
STAMP_PRE_BPS = 10.0
STAMP_POST_BPS = 5.0


def leg_rates(date: pd.Timestamp) -> tuple[float, float]:
    """返回 (buy_rate, sell_rate) 小数形式。"""
    buy = (COMM_BPS + SLIP_BPS) / 10000.0
    stamp = STAMP_PRE_BPS if date < STAMP_CUT_DATE else STAMP_POST_BPS
    sell = (COMM_BPS + SLIP_BPS + stamp) / 10000.0
    return buy, sell


def _weight_turnover(prev_w: dict[int, float], cur_w: dict[int, float]) -> tuple[float, float]:
    keys = set(prev_w.keys()) | set(cur_w.keys())
    inc = 0.0
    dec = 0.0
    for k in keys:
        d = cur_w.get(k, 0.0) - prev_w.get(k, 0.0)
        if d > 0.0:
            inc += d
        elif d < 0.0:
            dec += -d
    return inc, dec


def _equal_weights(indices: np.ndarray) -> dict[int, float]:
    n = len(indices)
    if n == 0:
        return {}
    w = 1.0 / n
    return {int(i): w for i in indices}


def _perf(r: np.ndarray, ann_factor: float) -> dict:
    r = np.asarray(r, dtype=float)
    if len(r) == 0:
        return {"ann_ret": float("nan"), "ann_vol": float("nan"), "sharpe": float("nan"), "mdd": float("nan")}
    mu = float(r.mean() * ann_factor)
    vol = float(r.std(ddof=1) * np.sqrt(ann_factor)) if len(r) > 1 else 0.0
    cum = np.cumprod(1.0 + r)
    peaks = np.maximum.accumulate(np.concatenate([[1.0], cum]))[1:]
    mdd = float(np.min(cum / peaks - 1.0))
    return {
        "ann_ret": round(mu, 6),
        "ann_vol": round(vol, 6),
        "sharpe": round(mu / vol, 4) if vol > 0 else float("nan"),
        "mdd": round(mdd, 6),
    }


def run_portfolio(
    signal: np.ndarray,
    fwd_ret: np.ndarray,
    active: np.ndarray,
    dates: pd.DatetimeIndex,
    step: int = 1,
    min_stocks: int = 50,
    return_ts: bool = False,
) -> tuple[dict, pd.DataFrame | None]:
    prev_long: dict[int, float] = {}
    prev_short: dict[int, float] = {}
    recs = []

    idxs = list(range(0, len(dates), step))
    for t in idxs:
        if t + step > len(dates):
            break
        a = active[:, t] & np.isfinite(signal[:, t]) & np.isfinite(fwd_ret[:, t])
        if a.sum() < min_stocks:
            continue
        idx = np.where(a)[0]
        x = signal[idx, t]
        if np.std(x) == 0:
            continue
        n = len(idx)
        r_ord = rankdata(x, method="ordinal")
        q = np.minimum(np.floor((r_ord - 1) * 5 / n).astype(int), 4)
        y = fwd_ret[idx, t]
        r_long = float(y[q == 4].mean())
        r_short = float(y[q == 0].mean())
        r_bench = float(y.mean())

        cur_long = _equal_weights(idx[q == 4])
        cur_short = _equal_weights(idx[q == 0])

        inc_l, dec_l = _weight_turnover(prev_long, cur_long)
        inc_s, dec_s = _weight_turnover(prev_short, cur_short)

        c_buy, c_sell = leg_rates(dates[t])
        # 多头：增仓=买入(c_buy)，减仓=卖出(c_sell)
        cost_long = c_buy * inc_l + c_sell * dec_l
        # 空头：增仓=卖出开空(c_sell)，减仓=买回平空(c_buy)
        cost_short = c_sell * inc_s + c_buy * dec_s

        gross_spread = r_long - r_short
        net_spread = gross_spread - cost_long - cost_short
        gross_long_ex = r_long - r_bench
        net_long_ex = gross_long_ex - cost_long

        recs.append({
            "date": dates[t],
            "r_long": r_long,
            "r_short": r_short,
            "r_bench": r_bench,
            "gross_spread": gross_spread,
            "net_spread": net_spread,
            "gross_long_ex": gross_long_ex,
            "net_long_ex": net_long_ex,
            "net_long": r_long - cost_long,
            "to_long": max(inc_l, dec_l),
            "to_short": max(inc_s, dec_s),
            "cost_long": cost_long,
            "cost_short": cost_short,
            "cost_total": cost_long + cost_short,
        })
        prev_long, prev_short = cur_long, cur_short

    df = pd.DataFrame(recs)
    ann_factor = 252.0 / step
    if df.empty:
        return {}, df if return_ts else None

    gs = _perf(df["gross_spread"].to_numpy(), ann_factor)
    ns = _perf(df["net_spread"].to_numpy(), ann_factor)
    gle = _perf(df["gross_long_ex"].to_numpy(), ann_factor)
    nle = _perf(df["net_long_ex"].to_numpy(), ann_factor)
    nl = _perf(df["net_long"].to_numpy(), ann_factor)
    gb = _perf(df["r_bench"].to_numpy(), ann_factor)

    summary = {
        "n_periods": int(len(df)),
        "gross_spread_ann": round(gs["ann_ret"] * 100, 2),
        "gross_spread_sharpe": gs["sharpe"],
        "gross_spread_mdd": round(gs["mdd"] * 100, 2),
        "net_spread_ann": round(ns["ann_ret"] * 100, 2),
        "net_spread_sharpe": ns["sharpe"],
        "net_spread_mdd": round(ns["mdd"] * 100, 2),
        "gross_long_ex_ann": round(gle["ann_ret"] * 100, 2),
        "gross_long_ex_sharpe": gle["sharpe"],
        "net_long_ex_ann": round(nle["ann_ret"] * 100, 2),
        "net_long_ex_sharpe": nle["sharpe"],
        "net_long_ex_mdd": round(nle["mdd"] * 100, 2),
        "net_long_ann": round(nl["ann_ret"] * 100, 2),
        "bench_ann": round(gb["ann_ret"] * 100, 2),
        "avg_to_long": round(float(df["to_long"].mean()), 4),
        "avg_to_short": round(float(df["to_short"].mean()), 4),
        "ann_cost_spread_pct": round(float(df["cost_total"].mean() * ann_factor * 100), 2),
        "ann_cost_long_pct": round(float(df["cost_long"].mean() * ann_factor * 100), 2),
    }
    return summary, df if return_ts else None


def build_ema(base_df, ev_idx, sc, codes, sig_dates, decay=0.31, gain=0.9):
    raw = (
        base_df.assign(v=sc[ev_idx])
        .groupby(["Stkcd", "signal_date"])["v"].sum()
        .unstack("signal_date")
        .reindex(index=codes, columns=sig_dates)
        .fillna(0.0)
        .to_numpy()
    )
    ema = np.zeros_like(raw)
    ema[:, 0] = gain * raw[:, 0]
    for t in range(1, raw.shape[1]):
        ema[:, t] = decay * ema[:, t - 1] + gain * raw[:, t]
    return ema


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(cf.PROCESSED_DATA_DIR.glob("*.csv"))
    df_all = pd.concat(
        [pd.read_csv(f, usecols=["content", "time", "related_code"], dtype=str, keep_default_na=False) for f in files],
        ignore_index=True,
    )
    df_all["related_code"] = df_all["related_code"].str.strip()
    df_all = df_all[df_all["related_code"] != ""].reset_index(drop=True)
    df_all["date"] = pd.to_datetime(df_all["time"]).dt.normalize()
    df_all = df_all[(df_all["date"] >= cf.START_DATE) & (df_all["date"] <= cf.END_DATE)].reset_index(drop=True)

    open_p = pd.read_csv(cf.CACHE_DIR / "prices_all_a_qfq_open.csv", index_col=0, parse_dates=True)
    open_p.index = pd.DatetimeIndex(open_p.index).normalize()
    open_p.columns = [str(c).zfill(6) for c in open_p.columns]
    open_p = open_p.where(open_p > 0)
    td = open_p.index
    codes = open_p.columns.tolist()
    code_set = set(codes)

    def prep(df_sub, d_st, d_en):
        sd = td[(td >= d_st) & (td <= d_en)]
        sig_d = cf.assign_signal_dates(df_sub["time"], td)
        in_ev = sig_d.notna() & (sig_d >= sd[0]) & (sig_d <= sd[-1]) & df_sub["related_code"].isin(code_set)
        ei = np.where(in_ev.to_numpy())[0]
        base = pd.DataFrame({"Stkcd": df_sub["related_code"].to_numpy()[ei], "signal_date": sig_d.to_numpy()[ei]})
        cnt = base.assign(c=1.0).groupby(["Stkcd", "signal_date"])["c"].sum().unstack("signal_date").reindex(index=codes, columns=sd).fillna(0.0).to_numpy()
        active = pd.DataFrame(cnt.T).rolling(5, min_periods=1).sum().T.to_numpy() > 0
        r1 = (open_p.shift(-1) / open_p - 1.0).reindex(sd).to_numpy().T
        r5 = (open_p.shift(-5) / open_p - 1.0).reindex(sd).to_numpy().T
        return base, ei, sd, cnt, active, r1, r5

    all_rows = []
    ts_keep = {}

    # 1. 2022-2026 全样本 (BGE, 活跃池)
    emb_bge = np.load(cf.CACHE_DIR / "news_embeddings.npy", mmap_mode="r")
    base1, ei1, sd1, cnt1, act1, r1_1, r5_1 = prep(df_all, cf.START_DATE, cf.END_DATE)
    bge_specs = [
        ("BGE|proto25|argmax_pair", "bge_proto25.npy", "argmax_pair"),
        ("BGE|macro_syn128|argmax_pair", "bge_macro_syn128.npy", "argmax_pair"),
        ("BGE|macro_syn128|mean_diff", "bge_macro_syn128.npy", "mean_diff"),
        ("BGE|ashare_syn128|mean_diff", "bge_ashare_syn128.npy", "mean_diff"),
    ]
    print("=== A. 2022-2026 全样本（活跃池，开盘价，统一实盘费率：买11bps，卖21/16bps）===")
    for label, fn, scoring in bge_specs:
        d = np.load(CACHE_EXP / fn)
        sc = np.empty(emb_bge.shape[0], dtype=np.float32)
        for s in range(0, emb_bge.shape[0], 40000):
            sc[s : s + 40000] = cf.compute_total_interpretation(np.asarray(emb_bge[s : s + 40000], dtype=np.float32), d, scoring=scoring)
        ema = build_ema(base1, ei1, sc, codes, sd1, decay=0.31, gain=0.9)
        for freq, step, rmat in [("daily", 1, r1_1), ("block_5d", 5, r5_1)]:
            sm, df_ts = run_portfolio(ema, rmat, act1, sd1, step=step, return_ts=(label == "BGE|macro_syn128|mean_diff" and freq == "block_5d"))
            row = {"window": "2022-2026", "universe": "active", "factor": label, "freq": freq, **sm}
            all_rows.append(row)
            if df_ts is not None:
                ts_keep[label] = df_ts
            print(f"  {label:32s} {freq:8s} | grossLS={sm['gross_spread_ann']:+6.2f}% netLS={sm['net_spread_ann']:+6.2f}% (Sh={sm['net_spread_sharpe']:+.2f}) | grossLex={sm['gross_long_ex_ann']:+6.2f}% netLex={sm['net_long_ex_ann']:+6.2f}% | TO(L/S)={sm['avg_to_long']:.2f}/{sm['avg_to_short']:.2f} cost={sm['ann_cost_spread_pct']:.1f}%")

    # 全样本 NAR_8 参考（统一开盘价 & 统一费率）
    logc1 = np.log1p(cnt1)
    nar1 = np.zeros_like(logc1)
    nar1[:, 0] = 0.2 * logc1[:, 0]
    for t in range(1, logc1.shape[1]):
        nar1[:, t] = 0.8 * nar1[:, t - 1] + 0.2 * logc1[:, t]
    nar1 = -nar1
    for freq, step, rmat in [("daily", 1, r1_1), ("block_5d", 5, r5_1)]:
        sm, df_ts = run_portfolio(nar1, rmat, act1, sd1, step=step, return_ts=(freq == "block_5d"))
        all_rows.append({"window": "2022-2026", "universe": "active", "factor": "REF|NAR_8", "freq": freq, **sm})
        if df_ts is not None:
            ts_keep["REF|NAR_8"] = df_ts
        print(f"  {'REF|NAR_8':32s} {freq:8s} | grossLS={sm['gross_spread_ann']:+6.2f}% netLS={sm['net_spread_ann']:+6.2f}% (Sh={sm['net_spread_sharpe']:+.2f}) | grossLex={sm['gross_long_ex_ann']:+6.2f}% netLex={sm['net_long_ex_ann']:+6.2f}% | TO(L/S)={sm['avg_to_long']:.2f}/{sm['avg_to_short']:.2f} cost={sm['ann_cost_spread_pct']:.1f}%")

    # 2. 2025 全年 (Jina-v3 classification, 活跃池，统一 11/16 bps)
    idx25 = np.load(CACHE_EXP / "news_2025_idx.npy")
    df25 = df_all.iloc[idx25].reset_index(drop=True)
    emb_j = np.asarray(np.load(CACHE_EXP / "news_2025_jina_cls.npy"), dtype=np.float32)
    base2, ei2, sd2, cnt2, act2, r1_2, r5_2 = prep(df25, "2025-01-01", "2025-12-31")
    print("\n=== B. 2025 全年（活跃池，开盘价，统一实盘费率：买11bps，卖16bps，一轮27bps）===")
    jina_specs = [
        ("Jina|macro_syn128|argmax_pair", "jina_classification_macro_syn128.npy", "argmax_pair"),
        ("Jina|macro_syn128|mean_diff", "jina_classification_macro_syn128.npy", "mean_diff"),
        ("Jina|ashare_syn128|mean_diff", "jina_classification_ashare_syn128.npy", "mean_diff"),
        ("Jina|ashare_syn128|LR_C1", "jina_classification_ashare_syn128.npy", "lr1"),
    ]
    for label, fn, scoring in jina_specs:
        d = np.load(CACHE_EXP / fn)
        if scoring == "lr1":
            y = np.array([1] * (d.shape[0] // 2) + [0] * (d.shape[0] // 2))
            sc = LogisticRegression(C=1.0, max_iter=1000).fit(d, y).decision_function(emb_j).astype(np.float32)
        else:
            sc = cf.compute_total_interpretation(emb_j, d, scoring=scoring)
        ema = build_ema(base2, ei2, sc, codes, sd2, decay=0.31, gain=0.9)
        for freq, step, rmat in [("daily", 1, r1_2), ("block_5d", 5, r5_2)]:
            sm, _ = run_portfolio(ema, rmat, act2, sd2, step=step)
            all_rows.append({"window": "2025", "universe": "active", "factor": label, "freq": freq, **sm})
            print(f"  {label:32s} {freq:8s} | grossLS={sm['gross_spread_ann']:+6.2f}% netLS={sm['net_spread_ann']:+6.2f}% (Sh={sm['net_spread_sharpe']:+.2f}) | grossLex={sm['gross_long_ex_ann']:+6.2f}% netLex={sm['net_long_ex_ann']:+6.2f}% | TO(L/S)={sm['avg_to_long']:.2f}/{sm['avg_to_short']:.2f} cost={sm['ann_cost_spread_pct']:.1f}%")

    # 2025 NAR_8 参考
    logc2 = np.log1p(cnt2)
    nar2 = np.zeros_like(logc2)
    nar2[:, 0] = 0.2 * logc2[:, 0]
    for t in range(1, logc2.shape[1]):
        nar2[:, t] = 0.8 * nar2[:, t - 1] + 0.2 * logc2[:, t]
    nar2 = -nar2
    for freq, step, rmat in [("daily", 1, r1_2), ("block_5d", 5, r5_2)]:
        sm, _ = run_portfolio(nar2, rmat, act2, sd2, step=step)
        all_rows.append({"window": "2025", "universe": "active", "factor": "REF|NAR_8", "freq": freq, **sm})
        print(f"  {'REF|NAR_8':32s} {freq:8s} | grossLS={sm['gross_spread_ann']:+6.2f}% netLS={sm['net_spread_ann']:+6.2f}% (Sh={sm['net_spread_sharpe']:+.2f}) | grossLex={sm['gross_long_ex_ann']:+6.2f}% netLex={sm['net_long_ex_ann']:+6.2f}% | TO(L/S)={sm['avg_to_long']:.2f}/{sm['avg_to_short']:.2f} cost={sm['ann_cost_spread_pct']:.1f}%")

    out_df = pd.DataFrame(all_rows)
    out_df.to_csv(OUT_DIR / "net_cost_summary.csv", index=False, encoding="utf-8-sig")

    # 保存费率参数元数据
    meta = {
        "commission_bps_each_side": COMM_BPS,
        "slippage_bps_each_side": SLIP_BPS,
        "stamp_tax_pre_20230828_sell_bps": STAMP_PRE_BPS,
        "stamp_tax_post_20230828_sell_bps": STAMP_POST_BPS,
        "buy_total_bps": COMM_BPS + SLIP_BPS,
        "sell_pre_total_bps": COMM_BPS + SLIP_BPS + STAMP_PRE_BPS,
        "sell_post_total_bps": COMM_BPS + SLIP_BPS + STAMP_POST_BPS,
        "round_trip_pre_bps": 2 * (COMM_BPS + SLIP_BPS) + STAMP_PRE_BPS,
        "round_trip_post_bps": 2 * (COMM_BPS + SLIP_BPS) + STAMP_POST_BPS,
        "short_borrow_fee_included": False,
        "execution_price": "qfq_open (T+1 open entry -> T+2 / T+6 open rebalance)",
    }
    with open(OUT_DIR / "cost_config.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 绘图：统一实盘费率下毛收益 vs 净收益对比（2022-2026 5日分块）
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    sub_b = out_df[(out_df["window"] == "2022-2026") & (out_df["freq"] == "block_5d")].copy()
    names = [
        "BGE\nproto25\n(argmax)",
        "BGE\nmacro_syn128\n(argmax)",
        "BGE\nmacro_syn128\n(mean_diff)",
        "BGE\nashare_syn128\n(mean_diff)",
        "参考:\nNAR_8\n(关注度反转)",
    ]
    x = np.arange(len(names))
    w = 0.20
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), facecolor="#F5F0E6")

    ax = axes[0]
    ax.set_facecolor("#FBF8F1")
    b1 = ax.bar(x - 1.5*w, sub_b["gross_spread_ann"], w, color="#5B9A3A", label="多空毛收益")
    b2 = ax.bar(x - 0.5*w, sub_b["net_spread_ann"], w, color="#D93B30", label="多空净收益")
    b3 = ax.bar(x + 0.5*w, sub_b["gross_long_ex_ann"], w, color="#6D8CA0", label="多头超额毛收益")
    b4 = ax.bar(x + 1.5*w, sub_b["net_long_ex_ann"], w, color="#C47E2B", label="多头超额净收益")
    ax.axhline(0, color="#22231F", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.3)
    ax.set_ylabel("年化收益率（%）", fontsize=10)
    ax.set_title("5 日分块组合：毛收益 vs 统一费率净收益\n（2022–2026 活跃池，开盘价口径）", fontsize=11.2, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=8.2, loc="best")
    ax.grid(axis="y", alpha=0.25, color="#B7B0A1", linestyle="--")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax = axes[1]
    ax.set_facecolor("#FBF8F1")
    for key, lbl, col, ls in [
        ("BGE|macro_syn128|mean_diff", "BGE+macro_syn128(mean_diff) 净多空", "#3F6D8E", "-"),
        ("REF|NAR_8", "NAR_8 净多空", "#D93B30", "-"),
    ]:
        df_ts = ts_keep[key]
        ax.plot(df_ts["date"], np.cumprod(1.0 + df_ts["gross_spread"].to_numpy()), color=col, lw=1.4, linestyle="--", alpha=0.75, label=lbl.replace("净", "毛"))
        ax.plot(df_ts["date"], np.cumprod(1.0 + df_ts["net_spread"].to_numpy()), color=col, lw=1.9, linestyle=ls, label=lbl)
    ax.axhline(1.0, color="#22231F", lw=0.8, linestyle=":")
    ax.set_ylabel("累计净值（初始 = 1.0）", fontsize=10)
    ax.set_title("5 日分块多空累计净值：毛 vs 净\n（买11bps，卖21/16bps，不含融券费）", fontsize=11.2, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=8.1, loc="best")
    ax.grid(alpha=0.25, color="#B7B0A1", linestyle="--")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    fig.suptitle("统一实盘交易费率下的开盘价组合回测表现", fontsize=13.5, fontweight="bold", color="#22231F", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "net_cost_comparison.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n结果与图表已保存到：{OUT_DIR}")


if __name__ == "__main__":
    main()

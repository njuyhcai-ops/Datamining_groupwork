import os
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FACTOR_DIR = DATA_DIR / "factor"
CACHE_DIR = DATA_DIR / "cache"
BACKTEST_DIR = DATA_DIR / "backtest"

FACTOR_START = "2022-01-01"
FACTOR_END = "2026-08-08"
PRICE_START = "20220101"
PRICE_END = datetime.now().strftime("%Y%m%d")  # 抓取到最新交易日，保证尾部有足够前向收益

UNIVERSE = "all_a"  # 全A股

# 获取全A股股票池（当前在市沪深两市，不含北交所与已退市股）
def get_universe():
    import akshare as ak

    sh = ak.stock_info_sh_name_code()
    sz = ak.stock_info_sz_name_code()
    sh_codes = sh["证券代码"].astype(str).str.zfill(6)
    sz_codes = sz["A股代码"].astype(str).str.zfill(6)
    codes = sorted(set(sh_codes.tolist() + sz_codes.tolist()))
    print(f"全A股股票池数量：{len(codes)}（沪深，不含北交所）")
    return codes

# 读取 factor 目录下所有日频文件，筛选股票池，构建 (date, asset) Series
def load_factor(universe_codes):
    parts = []
    for f in sorted(FACTOR_DIR.glob("*.csv")):
        date = pd.Timestamp(f.stem)
        d = pd.read_csv(f, dtype={"Stkcd": str}, usecols=["Stkcd", "factor_value"])
        d = d[d["Stkcd"].isin(universe_codes)]
        if d.empty:
            continue
        d["date"] = date
        parts.append(d)

    df = pd.concat(parts, ignore_index=True)
    df = df.set_index(["date", "Stkcd"])["factor_value"]
    df.index = df.index.set_names(["date", "asset"])
    print(f"因子数据：{len(df)} 条观测，{df.index.get_level_values('asset').nunique()} 只股票")
    return df

#给 6 位代码加市场前缀
def _market_symbol(code):
    if code.startswith("6"):
        return "sh" + code
    if code.startswith(("4", "8", "9")):
        return "bj" + code
    return "sz" + code

# 抓取前复权收盘价（并行 + 增量缓存，跳过腾讯接口不支持的北交所）
def fetch_prices(codes, adjust="qfq"):
    import akshare as ak
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cache_path = CACHE_DIR / f"prices_{UNIVERSE}_{adjust}.csv"
    if cache_path.exists():
        prices = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        missing = [c for c in codes if c not in prices.columns]
        if not missing:
            print(f"命中价格缓存：{cache_path}")
            return prices
        print(f"缓存缺少 {len(missing)} 只，继续抓取缺失部分")
    else:
        prices = pd.DataFrame()
        missing = codes

    def _fetch_one(code):
        if _market_symbol(code).startswith("bj"):
            return code, None  # 北交所历史行情腾讯接口不支持，跳过
        for attempt in range(3):
            try:
                df = ak.stock_zh_a_hist_tx(
                    symbol=_market_symbol(code),
                    start_date=PRICE_START,
                    end_date=PRICE_END,
                    adjust=adjust,
                )
                if df is not None and not df.empty:
                    s = pd.to_numeric(df["close"], errors="coerce")
                    s.index = pd.to_datetime(df["date"])
                    s.name = code
                    return code, s
                return code, None
            except Exception:
                time.sleep(1.0)
        return code, None

    series = {}
    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_fetch_one, c) for c in missing]
        for fut in as_completed(futs):
            code, s = fut.result()
            done += 1
            if s is not None:
                series[code] = s
            if done % 200 == 0:
                print(f"抓取进度：{done}/{len(missing)}")

    if series:
        new = pd.DataFrame(series).sort_index()
        prices = pd.concat([prices, new], axis=1).sort_index()

    prices = prices.reindex(columns=sorted(prices.columns))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache_path)
    print(f"价格数据：{prices.shape[0]} 个交易日 × {prices.shape[1]} 只股票，已缓存")
    return prices


def main():
    codes = get_universe()
    factor = load_factor(codes)
    prices = fetch_prices(codes, adjust="qfq")

    # 因子按交易日对齐：只保留有价格数据的交易日
    trading_dates = prices.index
    factor = factor[factor.index.get_level_values("date").isin(trading_dates)]
    prices = prices.loc[sorted(set(prices.index) & set(trading_dates))]

    from alphalens.utils import get_clean_factor_and_forward_returns
    from alphalens.tears import create_full_tear_sheet

    factor_data = get_clean_factor_and_forward_returns(
        factor,
        prices,
        quantiles=5,
        periods=(1, 5, 10),
        max_loss=0.35,
    )

    BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    factor_data.to_csv(BACKTEST_DIR / "factor_data.csv")

    # 本版本 alphalens-reloaded 的 tear sheet 通过 plt.show() 展示，
    # 无界面环境下重定向为保存 PNG 到 data/backtest。
    import matplotlib.pyplot as plt

    counter = {"n": 0}

    def _save_figure(*args, **kwargs):
        fig = plt.gcf()
        counter["n"] += 1
        title = fig.axes[0].get_title() if fig.axes else ""
        safe = "".join(ch if ch.isalnum() else "_" for ch in title).strip("_")
        fname = f"{counter['n']:02d}_{safe or 'figure'}.png"
        fig.savefig(BACKTEST_DIR / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)

    plt.show = _save_figure
    create_full_tear_sheet(factor_data)

    print(f"回测完成，图表与 factor_data.csv 已保存到 {BACKTEST_DIR}")


if __name__ == "__main__":
    main()

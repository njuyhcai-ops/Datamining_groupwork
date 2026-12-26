"""全 A 股新闻情绪因子回测（Alphalens，前复权开盘价口径）。

时点与交易逻辑（无前视偏差）：
1. `src/calculate_factor.py` 按交易日 09:25:00 截断归属新闻：
   - 交易日 T 09:25:00 之前发布的新闻 -> 归属 T 日因子；
   - 交易日 T 09:25:00 及之后（含盘中、T 日晚间）、周末/节假日发布的新闻 -> 归属 T+1 日因子。
2. 因此 `data/factor/{T+1}.csv` 中的因子在 T+1 日 09:25 前已完全可得，可在 T+1 日开盘价买入；
3. 本脚本使用前复权开盘价 `data/cache/prices_all_a_qfq_open.csv` 计算前向收益：
   - 1D 收益 = Open[T+2] / Open[T+1] - 1（T+1 开盘建仓，T+2 开盘换仓）
   - 5D 收益 = Open[T+6] / Open[T+1] - 1（T+1 开盘建仓，T+6 开盘换仓）
   - 10D 收益 = Open[T+11] / Open[T+1] - 1（T+1 开盘建仓，T+11 开盘换仓）
"""

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FACTOR_DIR = DATA_DIR / "factor"
CACHE_DIR = DATA_DIR / "cache"
BACKTEST_DIR = DATA_DIR / "backtest"

UNIVERSE = "all_a"  # 全A股（当前在市沪深两市，不含北交所与已退市股）
OPEN_PRICE_CACHE = CACHE_DIR / f"prices_{UNIVERSE}_qfq_open.csv"
PERIODS = (1, 5, 10)
QUANTILES = 5
MAX_LOSS = 0.35


# 读取前复权开盘价缓存（由 src/fetch_open_prices.py 生成）
def load_open_prices():
    if not OPEN_PRICE_CACHE.exists():
        raise FileNotFoundError(
            f"缺少前复权开盘价缓存：{OPEN_PRICE_CACHE}；"
            "请先运行 python src/fetch_open_prices.py 生成开盘价数据。"
        )
    prices = pd.read_csv(OPEN_PRICE_CACHE, index_col=0, parse_dates=True)
    prices.index = pd.DatetimeIndex(prices.index).normalize()
    prices = prices.sort_index()
    prices.columns = [str(c).zfill(6) for c in prices.columns]
    prices = prices.apply(pd.to_numeric, errors="coerce")
    prices = prices.where(prices > 0)
    print(
        f"加载前复权开盘价缓存：{OPEN_PRICE_CACHE} "
        f"（{prices.shape[0]} 个交易日：{prices.index[0]:%Y-%m-%d} ~ {prices.index[-1]:%Y-%m-%d}，"
        f"{prices.shape[1]} 只股票）"
    )
    return prices


# 读取 factor 目录下所有交易日因子文件，校验无旧版自然日口径残留，并构建 (date, asset) Series
def load_factor(universe_codes, trading_dates):
    files = sorted(
        f for f in FACTOR_DIR.glob("*.csv") if re.fullmatch(r"\d{4}-\d{2}-\d{2}", f.stem)
    )
    if not files:
        raise FileNotFoundError(
            f"未找到因子文件：{FACTOR_DIR}；请先运行 python src/calculate_factor.py。"
        )

    trading_set = set(pd.DatetimeIndex(trading_dates).normalize())
    file_dates = [pd.Timestamp(f.stem).normalize() for f in files]
    non_trading = [d for d in file_dates if d not in trading_set]
    if non_trading:
        sample = ", ".join(f"{d:%Y-%m-%d}" for d in non_trading[:5])
        raise ValueError(
            f"检测到 {len(non_trading)} 个非交易日因子文件（例如 {sample}），"
            "说明 data/factor/ 仍为旧版自然日口径（存在 T 日晚间新闻的前视偏差）。"
            "请先重新运行 python src/calculate_factor.py 生成按 09:25 截断的交易日因子后再回测。"
        )

    universe_set = set(universe_codes)
    parts = []
    for f, date in zip(files, file_dates):
        d = pd.read_csv(f, dtype={"Stkcd": str}, usecols=["Stkcd", "factor_value"])
        d["Stkcd"] = d["Stkcd"].str.strip().str.zfill(6)
        d = d[d["Stkcd"].isin(universe_set)]
        if d.empty:
            continue
        d["date"] = date
        parts.append(d)

    if not parts:
        raise ValueError("因子与开盘价股票池没有重叠观测，请检查股票代码格式。")

    df = pd.concat(parts, ignore_index=True)
    factor = df.set_index(["date", "Stkcd"])["factor_value"].sort_index()
    factor.index = factor.index.set_names(["date", "asset"])
    dates_idx = factor.index.get_level_values("date")
    print(
        f"因子数据：{len(factor)} 条观测，"
        f"{dates_idx.nunique()} 个交易日（{dates_idx.min():%Y-%m-%d} ~ {dates_idx.max():%Y-%m-%d}），"
        f"{factor.index.get_level_values('asset').nunique()} 只股票"
    )
    return factor


def _filter_tradable_at_open(factor, open_prices):
    """剔除建仓当日开盘价缺失（未上市或停牌）的观测，避免按前值填充价格虚拟建仓。"""
    tradable = open_prices.notna().stack()
    tradable.index = tradable.index.set_names(["date", "asset"])
    mask = tradable.reindex(factor.index, fill_value=False).to_numpy()
    dropped = int((~mask).sum())
    if dropped:
        print(f"剔除建仓日开盘价缺失（停牌/未上市）的观测：{dropped} 条")
    return factor.loc[mask]


def _import_alphalens():
    try:
        from alphalens.tears import create_full_tear_sheet
        from alphalens.utils import get_clean_factor_and_forward_returns
    except ModuleNotFoundError:
        pydeps = PROJECT_ROOT / ".pydeps"
        if pydeps.exists() and str(pydeps) not in sys.path:
            sys.path.append(str(pydeps))
        from alphalens.tears import create_full_tear_sheet
        from alphalens.utils import get_clean_factor_and_forward_returns
    return get_clean_factor_and_forward_returns, create_full_tear_sheet


def main():
    open_prices = load_open_prices()
    codes = open_prices.columns.tolist()
    factor = load_factor(codes, open_prices.index)
    factor = _filter_tradable_at_open(factor, open_prices)

    # 保持 open_prices 包含因子期末之后的交易日，以确保尾部日期有完整 1/5/10 日开盘到开盘收益
    get_clean_factor_and_forward_returns, create_full_tear_sheet = _import_alphalens()
    factor_data = get_clean_factor_and_forward_returns(
        factor,
        open_prices,
        quantiles=QUANTILES,
        periods=PERIODS,
        max_loss=MAX_LOSS,
    )

    BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    for old_png in BACKTEST_DIR.glob("[0-9][0-9]_*.png"):
        old_png.unlink()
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

    print(
        f"开盘价回测完成（T 日晚间新闻 -> T+1 开盘买入 -> T+2/T+6/T+11 开盘换仓），"
        f"图表与 factor_data.csv 已保存到 {BACKTEST_DIR}"
    )


if __name__ == "__main__":
    main()

"""
抓取前复权开盘价，供 "D 日开盘前可得信息 -> D 日开盘买入" 的回测使用。

数据源：东方财富日 K 线接口（klt=101, fqt=1 前复权），只取 date/open/close。
代码范围与交易日轴与 data/cache/prices_all_a_qfq.csv（原收盘价缓存）保持一致，
输出 data/cache/prices_all_a_qfq_open.csv（index=交易日, columns=股票代码）。

接口访问较慢且偶发 502/超时，因此按股票写入 .open_price_cache/{code}.csv 断点
续跑；重跑本脚本时会跳过已成功缓存的股票。全部完成后会合并、校验并删除断点
目录中的内容由使用者自行决定。

用法：
    python src/fetch_open_prices.py --workers 32
    python src/fetch_open_prices.py --workers 32 --force   # 忽略断点重抓
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
CLOSE_CACHE = CACHE_DIR / "prices_all_a_qfq.csv"
OPEN_CACHE = CACHE_DIR / "prices_all_a_qfq_open.csv"
CHECKPOINT_DIR = PROJECT_ROOT / ".open_price_cache"


def _secid(code: str) -> str:
    """东方财富证券 ID：沪市 1.xxxxxx，深市 0.xxxxxx。"""
    if code.startswith("6"):
        return f"1.{code}"
    if code.startswith(("0", "3")):
        return f"0.{code}"
    raise ValueError(f"不支持的代码前缀：{code}")


def _request_klines(code: str, start: str, end: str) -> pd.DataFrame:
    params = {
        "secid": _secid(code),
        # 只请求日期、开盘、收盘，响应约 28KB/只，显著小于全字段
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53",
        "klt": "101",
        "fqt": "1",
        "beg": start,
        "end": end,
        "lmt": "1000000",
    }
    url = "http://push2his.eastmoney.com/api/qt/stock/kline/get?" + urlencode(params)
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=60) as response:
        raw = response.read()
    doc = json.loads(raw.decode("utf-8"))
    data = doc.get("data")
    if not isinstance(data, dict) or not data.get("klines"):
        raise RuntimeError(f"{code}: 接口无数据或返回异常（rc={doc.get('rc')}）")

    rows = []
    for line in data["klines"]:
        parts = line.split(",")
        if len(parts) < 3:
            continue
        rows.append((parts[0], parts[1], parts[2]))
    df = pd.DataFrame(rows, columns=["date", "open", "close"])
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="raise")
    df["open"] = pd.to_numeric(df["open"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").drop_duplicates("date")
    return df.reset_index(drop=True)


def _fetch_with_retry(code: str, start: str, end: str, retries: int) -> pd.DataFrame:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            return _request_klines(code, start, end)
        except Exception as err:  # 网络抖动、502、接口限频等
            last_err = err
            time.sleep(min(1.5 * (attempt + 1), 8.0))
    raise RuntimeError(f"{code}: 重试 {retries} 次仍失败：{last_err!r}")


def _checkpoint_path(code: str) -> Path:
    return CHECKPOINT_DIR / f"{code}.csv"


def _load_checkpoint(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, dtype={"date": str})
        if df.empty or not {"date", "open", "close"}.issubset(df.columns):
            return None
        df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="raise")
        if df["date"].duplicated().any():
            return None
        return df
    except Exception:
        return None


def _fetch_and_cache(code: str, start: str, end: str, retries: int) -> tuple[str, str]:
    path = _checkpoint_path(code)
    if _load_checkpoint(path) is not None:
        return code, "cached"
    if path.exists():
        path.unlink()
    try:
        df = _fetch_with_retry(code, start, end, retries)
        if df.empty:
            return code, "empty"
        tmp = path.with_suffix(".csv.tmp")
        df.to_csv(tmp, index=False, lineterminator="\n")
        os.replace(tmp, path)
        return code, "fetched"
    except Exception as err:
        return code, f"failed: {err}"


def _merge(codes: list[str], trading_dates: pd.DatetimeIndex) -> pd.DataFrame:
    OPEN_CACHE.parent.mkdir(parents=True, exist_ok=True)
    close_cache = pd.read_csv(CLOSE_CACHE, index_col=0, parse_dates=True)
    opens: list[pd.Series] = []
    closes: list[pd.Series] = []
    missing: list[str] = []
    for code in codes:
        df = _load_checkpoint(_checkpoint_path(code))
        if df is None or df.empty:
            missing.append(code)
            continue
        df = df.set_index("date").reindex(trading_dates)
        opens.append(df["open"].rename(code))
        closes.append(df["close"].rename(code))
    if missing:
        raise RuntimeError(f"缺少 {len(missing)} 只股票的断点数据，例如：{missing[:10]}")

    open_df = pd.concat(opens, axis=1).reindex(index=trading_dates, columns=codes)
    api_close = pd.concat(closes, axis=1).reindex(index=trading_dates, columns=codes)
    open_df.index.name = "date"
    open_df = open_df.sort_index()
    open_df.to_csv(OPEN_CACHE, lineterminator="\n")

    # 用接口返回的收盘价对照原有腾讯缓存，确认前复权价格体系和交易日轴一致
    diff = (api_close - close_cache.reindex(index=open_df.index, columns=open_df.columns)).abs()
    both = diff.notna()
    n_compared = int(both.sum().sum())
    n_different = int(((diff > 1e-9) & both).sum().sum())
    max_diff = float(diff.where(both).max().max()) if n_compared else float("nan")
    print(
        f"收盘价对照：{n_compared:,} 个重叠观测，{n_different:,} 个有差异"
        f"（{n_different / max(n_compared, 1):.3%}），最大绝对差 {max_diff:.3f}"
    )
    print(
        f"开盘价缺失：{int(open_df.isna().sum().sum()):,} / {open_df.size:,} "
        f"({open_df.isna().sum().sum() / open_df.size:.2%})；"
        f"全缺失股票 {int(open_df.isna().all(axis=0).sum())} 只"
    )
    print(f"已保存：{OPEN_CACHE}（{open_df.shape[0]} 个交易日 × {open_df.shape[1]} 只股票）")
    return open_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    close_cache = pd.read_csv(CLOSE_CACHE, index_col=0, parse_dates=True)
    codes = [str(c).zfill(6) for c in close_cache.columns]
    close_cache.columns = codes
    # 统一日期轴（原缓存日期形如 YYYY-MM-DD，读入后为 Timestamp）
    trading_dates = pd.DatetimeIndex(close_cache.index).normalize()
    start = trading_dates.min().strftime("%Y%m%d")
    end = trading_dates.max().strftime("%Y%m%d")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    if args.force:
        for path in CHECKPOINT_DIR.glob("*.csv"):
            path.unlink()

    pending: list[str] = []
    cached = 0
    for code in codes:
        path = _checkpoint_path(code)
        if _load_checkpoint(path) is not None:
            cached += 1
        else:
            pending.append(code)
    print(
        f"价格缓存：{len(trading_dates)} 个交易日（{start}~{end}），{len(codes)} 只股票；"
        f"断点已缓存 {cached}，待抓 {len(pending)}，并发 {args.workers}"
    )

    failures: list[tuple[str, str]] = []
    if pending:
        done = cached
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(_fetch_and_cache, code, start, end, args.retries): code
                for code in pending
            }
            for future in as_completed(futures):
                code = futures[future]
                try:
                    _, status = future.result()
                except Exception as err:
                    status = f"failed: {err!r}"
                done += 1
                if status != "fetched":
                    failures.append((code, status))
                    print(f"! {code}: {status}", flush=True)
                if done % 100 == 0 or done == len(codes):
                    print(f"进度：{done}/{len(codes)}（失败 {len(failures)}）", flush=True)

    if failures:
        print(f"有 {len(failures)} 只失败，例如：{failures[:5]}")
        raise SystemExit(1)

    _merge(codes, trading_dates)


if __name__ == "__main__":
    main()

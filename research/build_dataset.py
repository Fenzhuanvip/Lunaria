#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""批量拉取行情并构建因子面板数据。

示例:
  python3 research/build_dataset.py --source ak --start 2023-12-11 \
      --cachedir cache --outdir research_data

缓存策略: 每只股票每次全量重拉并覆盖缓存（避免前复权基准漂移）;
拉取失败(限流等)时回退上次缓存, 保证流水线可运行。
"""
from __future__ import annotations

import argparse
import datetime as dt
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_stock import FETCHERS  # noqa: E402

from factor import FACTOR_COLS, LABEL_COL, compute_factors  # noqa: E402

DEFAULT_SYMBOLS = (
    "600519,000001,000333,600036,300750,601318,000858,600276,601888,300059,"
    "600887,002415,000651,601012,600900,603288,002714,300015,600030,688111"
)

RENAME = {"日期": "date", "开盘": "open", "最高": "high", "最低": "low",
          "收盘": "close", "成交量": "volume", "成交额": "amount"}
KEEP = ["date", "open", "high", "low", "close", "volume", "amount"]


def csv_name(source: str, symbol: str) -> str:
    prefix = "AK" if source == "ak" else "YF"
    return f"{prefix}_{symbol.replace('.', '_')}.csv"


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """统一列名与类型（兼容东财中文列 / 新浪与yfinance英文列）。"""
    df = df.rename(columns=RENAME)
    df.columns = [str(c).strip().lower() for c in df.columns]
    keep = [k for k in KEEP if k in df.columns]
    df = df[keep].copy()
    df["date"] = df["date"].astype(str).str[:10]
    for col in keep[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["close"])


def load_one(symbol: str, source: str, start: str, end: str,
             cachedir: pathlib.Path):
    path = cachedir / csv_name(source, symbol)
    try:
        FETCHERS[source](symbol, start, end, cachedir)
        df = pd.read_csv(path)
        note = "已更新"
    except Exception as exc:  # 限流/网络问题时用上次缓存兜底
        if not path.exists():
            raise
        df = pd.read_csv(path)
        note = f"回退缓存(本次拉取失败: {exc.__class__.__name__})"
    df = normalize(df)
    if len(df) < 60:
        raise ValueError(f"有效数据不足: 仅 {len(df)} 行")
    df = compute_factors(df).dropna(subset=FACTOR_COLS + [LABEL_COL])
    return df, note


def main() -> int:
    default_start = (dt.date.today() - dt.timedelta(days=1096)).isoformat()
    parser = argparse.ArgumentParser(description="构建因子面板数据")
    parser.add_argument("--source", choices=FETCHERS, default="ak")
    parser.add_argument("--symbols", default=DEFAULT_SYMBOLS,
                        help="逗号分隔, 留空用默认 20 只池")
    parser.add_argument("--start", default=default_start)
    parser.add_argument("--end", default=dt.date.today().isoformat())
    parser.add_argument("--cachedir", default="cache")
    parser.add_argument("--outdir", default="research_data")
    args = parser.parse_args()

    cachedir = pathlib.Path(args.cachedir)
    outdir = pathlib.Path(args.outdir)
    cachedir.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    parts, failed = [], []
    for symbol in symbols:
        try:
            df, note = load_one(symbol, args.source, args.start, args.end,
                                cachedir)
            df["symbol"] = symbol
            parts.append(df)
            print(f"{symbol}: {len(df)} 行 [{note}]", flush=True)
        except Exception as exc:
            failed.append(symbol)
            print(f"::error::{symbol} 失败: {exc}", file=sys.stderr, flush=True)

    if not parts:
        print("::error::无任何股票数据可用", file=sys.stderr)
        return 1

    panel = pd.concat(parts, ignore_index=True)
    out = outdir / "dataset.csv"
    panel.to_csv(out, index=False)
    print(f"面板: {panel['symbol'].nunique()} 只 × "
          f"{panel['date'].nunique()} 个交易日 × "
          f"{len(FACTOR_COLS)} 因子, 标签 {LABEL_COL}, 共 {len(panel)} 行")
    print(f"日期范围: {panel['date'].min()} ~ {panel['date'].max()}")
    print(f"输出: {out}")
    if failed:
        print(f"失败 {len(failed)}/{len(symbols)}: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

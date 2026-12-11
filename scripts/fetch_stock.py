#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""股票日线数据拉取脚本。

数据源:
  ak  — A股，akshare（免费，无需注册，走国内行情源）
  yf  — 美股/港股，yfinance（需服务器可访问外网）

示例:
  python3 scripts/fetch_stock.py --source ak --symbols 600519,000001 --start 2024-01-01
  python3 scripts/fetch_stock.py --source yf --symbols AAPL,0700.HK --start 2024-01-01 --end 2026-01-01

产物: 每只股票一个 CSV，写入 --outdir（默认 dist）。
"""
from __future__ import annotations

import argparse
import datetime as dt
import pathlib
import sys

TODAY = dt.date.today().isoformat()


def _ak_sina_daily(ak, symbol: str, start_s: str, end_s: str):
    """新浪源日线（列名为英文 date/open/high/low/close/volume 等）。"""
    if symbol.startswith(("6", "9")):
        sina = "sh" + symbol
    elif symbol.startswith(("4", "8")):
        sina = "bj" + symbol
    else:
        sina = "sz" + symbol
    # akshare 1.20.46 起接口更名为 stock_zh_a_hist_sina，兼容旧版回退
    fetch_sina = getattr(ak, "stock_zh_a_hist_sina", None) or ak.stock_zh_a_daily
    return fetch_sina(
        symbol=sina, start_date=start_s, end_date=end_s, adjust="qfq"
    )


def fetch_ak(symbol: str, start: str, end: str, outdir: pathlib.Path) -> str:
    """A股日线（前复权）。首选东方财富源，限流/不可用时自动回退新浪源。"""
    import akshare as ak  # 延迟导入，按需加载

    start_s = start.replace("-", "")
    end_s = end.replace("-", "")
    try:
        # akshare 1.20.46 起接口更名为 stock_zh_a_hist_em，兼容旧版回退
        fetch_hist = getattr(ak, "stock_zh_a_hist_em", None) or ak.stock_zh_a_hist
        df = fetch_hist(
            symbol=symbol,
            period="daily",
            start_date=start_s,
            end_date=end_s,
            adjust="qfq",
        )
    except Exception as em_exc:
        try:
            df = _ak_sina_daily(ak, symbol, start_s, end_s)
        except Exception as sina_exc:
            raise ValueError(
                f"东财源失败: {em_exc}; 新浪源失败: {sina_exc}"
            ) from em_exc
    if df is None or df.empty:
        raise ValueError(f"akshare 返回空数据: {symbol}")
    path = outdir / f"AK_{symbol}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return f"{symbol}: {len(df)} 行 -> {path}"


def fetch_yf(symbol: str, start: str, end: str, outdir: pathlib.Path) -> str:
    """美股/港股日线，yfinance。"""
    import yfinance as yf

    df = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=True)
    if df is None or df.empty:
        raise ValueError(f"yfinance 返回空数据: {symbol}")
    path = outdir / f"YF_{symbol.replace('.', '_')}.csv"
    df.to_csv(path, encoding="utf-8-sig")
    return f"{symbol}: {len(df)} 行 -> {path}"


FETCHERS = {"ak": fetch_ak, "yf": fetch_yf}


def main() -> int:
    parser = argparse.ArgumentParser(description="拉取股票日线数据导出 CSV")
    parser.add_argument("--source", choices=FETCHERS, required=True,
                        help="数据源: ak=A股, yf=美股/港股")
    parser.add_argument("--symbols", required=True, help="逗号分隔的股票代码")
    parser.add_argument("--start", default="2024-01-01", help="开始日期 YYYY-MM-DD")
    parser.add_argument("--end", default=TODAY, help="结束日期 YYYY-MM-DD，默认今天")
    parser.add_argument("--outdir", default="dist", help="CSV 输出目录")
    args = parser.parse_args()

    if args.start > args.end:
        parser.error(f"--start {args.start} 晚于 --end {args.end}")

    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    fetch = FETCHERS[args.source]
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    if not symbols:
        parser.error("--symbols 不能为空")

    failed: list[str] = []
    for symbol in symbols:
        try:
            print(fetch(symbol, args.start, args.end, outdir), flush=True)
        except Exception as exc:  # 单只失败不中断其余，最后统一报错
            failed.append(symbol)
            print(f"::error::{symbol} 拉取失败: {exc}", file=sys.stderr, flush=True)

    if failed:
        print(f"失败 {len(failed)}/{len(symbols)}: {', '.join(failed)}")
        return 1
    print(f"全部完成: {len(symbols)} 只股票 -> {outdir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

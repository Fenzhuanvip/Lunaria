#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构建全市场因子面板数据（动态股票池 + 分批限流退避 + parquet 输出）。

股票池（--universe, 与 --symbols 二选一, symbols 优先）:
  all      全 A（剔除 ST/退市），akshare 全 A 快照一次获取
  hs300 / zz500 / csi1000   中证指数成分（中证指数公司接口）

示例:
  python3 research/build_dataset.py --universe all --start 2023-12-11 \
      --cachedir cache --outdir research_data

限流策略: 批间 sleep + 瞬时错误指数退避重试(30/60/120s);
单只最终失败回退上次缓存; 全市场约 5000 只, 预计 2-3 小时。
"""
from __future__ import annotations

import argparse
import datetime as dt
import pathlib
import sys
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_stock import FETCHERS  # noqa: E402

from factor import FACTOR_COLS, LABEL_COL, compute_factors  # noqa: E402

RATE_HINTS = ("限流", "断开", "rate limit", "push2", "too many",
              "timed out", "timeout", "connection")
INDEX_CODES = {"hs300": "000300", "zz500": "000905", "csi1000": "000852"}


def _clean_a_pool(pairs) -> list[str]:
    return [c for c, n in pairs
            if "ST" not in n.upper() and "退" not in n]


def get_universe(name: str, retries: int = 2) -> list[str]:
    """动态获取股票池代码列表（去重保序）。

    all: 首选东财快照（GitHub Actions 海外 runner 可达, 但本机易限流）,
    失败退避重试后回退交易所列表接口（本机友好, 但对海外 IP 有地域拦截）。
    指数成分: 中证指数公司官网。
    """
    import akshare as ak
    if name == "all":
        pool, last_exc = None, None
        for attempt in range(retries + 1):
            try:
                snap = ak.stock_zh_a_spot_em()
                pool = _clean_a_pool(
                    list(zip(snap["代码"].astype(str),
                             snap["名称"].astype(str))))
                break
            except Exception as exc:
                last_exc = exc
                if attempt < retries:
                    wait = 30 * (2 ** attempt)
                    print(f"  全A快照(东财)失败, 退避 {wait}s: "
                          f"{exc.__class__.__name__}", file=sys.stderr,
                          flush=True)
                    time.sleep(wait)
        if pool is None:
            print("  东财快照不可用, 回退交易所列表接口...", file=sys.stderr,
                  flush=True)
            info = ak.stock_info_a_code_name()
            pool = _clean_a_pool(
                list(zip(info["code"].astype(str),
                         info["name"].astype(str))))
    elif name in INDEX_CODES:
        cons = ak.index_stock_cons_csindex(INDEX_CODES[name])
        pool = cons["成分券代码"].astype(str).tolist()
    else:
        raise ValueError(f"未知股票池: {name}")
    seen, out = set(), []
    for c in pool:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def is_transient(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(h in msg for h in RATE_HINTS)


def fetch_with_retry(symbol: str, source: str, start: str, end: str,
                     cachedir: pathlib.Path, retries: int = 3) -> str:
    """单只拉取, 瞬时错误指数退避重试, 最终抛出由上层走缓存兜底。"""
    for attempt in range(retries + 1):
        try:
            FETCHERS[source](symbol, start, end, cachedir)
            return "已更新"
        except Exception as exc:
            if attempt < retries and is_transient(exc):
                wait = 30 * (2 ** attempt)
                print(f"  {symbol} 瞬时错误, 退避 {wait}s "
                      f"({attempt + 1}/{retries}): {exc.__class__.__name__}",
                      file=sys.stderr, flush=True)
                time.sleep(wait)
                continue
            raise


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


RENAME = {"日期": "date", "开盘": "open", "最高": "high", "最低": "low",
          "收盘": "close", "成交量": "volume", "成交额": "amount"}
KEEP = ["date", "open", "high", "low", "close", "volume", "amount"]


def load_one(symbol: str, source: str, start: str, end: str,
             cachedir: pathlib.Path, retries: int):
    path = cachedir / csv_name(source, symbol)
    try:
        note = fetch_with_retry(symbol, source, start, end, cachedir, retries)
        df = pd.read_csv(path)
    except Exception as exc:
        if not path.exists():
            raise
        df = pd.read_csv(path)
        note = f"回退缓存(拉取失败: {exc.__class__.__name__})"
    df = normalize(df)
    if len(df) < 60:
        raise ValueError(f"有效数据不足: 仅 {len(df)} 行")
    df = compute_factors(df).dropna(subset=FACTOR_COLS + [LABEL_COL])
    return df, note


def main() -> int:
    default_start = (dt.date.today() - dt.timedelta(days=1096)).isoformat()
    parser = argparse.ArgumentParser(description="构建全市场因子面板")
    parser.add_argument("--universe", default="all",
                        choices=["all", "hs300", "zz500", "csi1000"])
    parser.add_argument("--symbols", default="",
                        help="逗号分隔自定义列表, 非空时覆盖 --universe")
    parser.add_argument("--source", choices=FETCHERS, default="ak")
    parser.add_argument("--start", default=default_start)
    parser.add_argument("--end", default=dt.date.today().isoformat())
    parser.add_argument("--cachedir", default="cache")
    parser.add_argument("--outdir", default="research_data")
    parser.add_argument("--batch-size", type=int, default=50,
                        help="每批数量, 批间 sleep")
    parser.add_argument("--batch-pause", type=float, default=2.0,
                        help="批间暂停秒数")
    parser.add_argument("--retries", type=int, default=3,
                        help="单只瞬时错误重试次数")
    args = parser.parse_args()

    cachedir = pathlib.Path(args.cachedir)
    outdir = pathlib.Path(args.outdir)
    cachedir.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.symbols.strip():
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
        pool_desc = "自定义列表"
    else:
        print(f"获取股票池 {args.universe} ...", flush=True)
        symbols = get_universe(args.universe)
        pool_desc = args.universe
    print(f"股票池[{pool_desc}]: {len(symbols)} 只, "
          f"范围 {args.start} ~ {args.end}", flush=True)

    t0 = time.time()
    parts, failed = [], []
    n_ok = n_cache = 0
    for i, symbol in enumerate(symbols, 1):
        try:
            df, note = load_one(symbol, args.source, args.start, args.end,
                                cachedir, args.retries)
            df["symbol"] = symbol
            parts.append(df)
            if "回退" in note:
                n_cache += 1
            else:
                n_ok += 1
        except Exception as exc:
            failed.append(symbol)
            print(f"::error::{symbol} 失败: {exc}", file=sys.stderr,
                  flush=True)
        if i % args.batch_size == 0:
            elapsed = time.time() - t0
            print(f"进度 {i}/{len(symbols)} ({i / len(symbols):.0%}), "
                  f"成功 {n_ok}, 回退 {n_cache}, 失败 {len(failed)}, "
                  f"耗时 {elapsed / 60:.1f}m", flush=True)
            if i < len(symbols):
                time.sleep(args.batch_pause)

    if not parts:
        print("::error::无任何股票数据可用", file=sys.stderr)
        return 1

    panel = pd.concat(parts, ignore_index=True)
    out = outdir / "dataset.parquet"
    panel.to_parquet(out, index=False)
    print(f"面板: {panel['symbol'].nunique()} 只 × "
          f"{panel['date'].nunique()} 个交易日 × "
          f"{len(FACTOR_COLS)} 因子, 共 {len(panel)} 行", flush=True)
    print(f"日期范围: {panel['date'].min()} ~ {panel['date'].max()}")
    print(f"输出: {out} (parquet, "
          f"{out.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"拉取汇总: 直接成功 {n_ok}, 回退缓存 {n_cache}, "
          f"失败 {len(failed)}/{len(symbols)}, 总耗时 "
          f"{(time.time() - t0) / 60:.1f} 分钟", flush=True)
    if failed:
        (outdir / "failed_symbols.txt").write_text("\n".join(failed),
                                                   encoding="utf-8")
        print(f"失败清单已写入 {outdir}/failed_symbols.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())

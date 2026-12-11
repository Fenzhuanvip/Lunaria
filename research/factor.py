# -*- coding: utf-8 -*-
"""基础量价因子库与标签构造。

输入: 单只股票标准化日线 DataFrame（列: date, open, high, low, close, volume）
输出: 附加因子列与标签列的 DataFrame（按 date 升序）

因子集:
  RET_5 / RET_20   5 / 20 日动量
  VOL_20           20 日收益率波动率
  VSTD_20          成交量变异系数（波动/均值）
  VROC_5           5 日量能变化率
  MA_RATIO         MA5 / MA20 - 1
  AMP_20           20 日平均振幅
  RSI_14           相对强弱
  BOLL_POS         布林带位置 (C-MA20)/(2*STD20)
标签:
  RET_FWD_5        未来 5 日收益（预测目标）
"""
import numpy as np
import pandas as pd

FACTOR_COLS = [
    "RET_5", "RET_20", "VOL_20", "VSTD_20", "VROC_5",
    "MA_RATIO", "AMP_20", "RSI_14", "BOLL_POS",
]
LABEL_COL = "RET_FWD_5"
HORIZON = 5


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def compute_factors(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date").reset_index(drop=True)
    c, v = df["close"], df["volume"]

    df["RET_5"] = c.pct_change(5)
    df["RET_20"] = c.pct_change(20)
    df["VOL_20"] = c.pct_change().rolling(20).std()
    df["VSTD_20"] = v.rolling(20).std() / v.rolling(20).mean().replace(0, np.nan)
    df["VROC_5"] = v.pct_change(5)
    df["MA_RATIO"] = c.rolling(5).mean() / c.rolling(20).mean() - 1
    df["AMP_20"] = ((df["high"] - df["low"]) / c.shift(1)).rolling(20).mean()
    df["RSI_14"] = _rsi(c)
    ma20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std().replace(0, np.nan)
    df["BOLL_POS"] = (c - ma20) / (2 * sd20)
    df[LABEL_COL] = c.shift(-HORIZON) / c - 1
    return df

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LightGBM 因子模型训练与评估（预测未来 5 日收益 RET_FWD_5）。

- 输入自适应: parquet / csv
- 特征默认仅用因子列（相对量, 跨股票可比）; --use-raw 可纳入原始价量
- 时间序列切分 70/15/15（按交易日切, 避免标签泄漏）
- 评估: RankIC / ICIR / IC>0 占比 / 5 分层多空价差
产出: model.txt / feature_importance.csv / report.json / predictions.csv
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from factor import FACTOR_COLS, LABEL_COL  # noqa: F401

EXCLUDE = {"date", "symbol", LABEL_COL}
MIN_GROUP = 20  # 每日横截面少于该样本数时跳过 IC/分层计算


def load_dataset(path: pathlib.Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def split_by_date(dates: pd.Series):
    uniq = np.sort(dates.unique())
    n = len(uniq)
    i1, i2 = int(n * 0.7), int(n * 0.85)
    return uniq[:i1], uniq[i1:i2], uniq[i2:]


def rank_ic(df: pd.DataFrame) -> np.ndarray:
    ics = []
    for _, g in df.groupby("date"):
        if len(g) < MIN_GROUP:
            continue
        r, _ = spearmanr(g["pred"], g[LABEL_COL])
        if not np.isnan(r):
            ics.append(r)
    return np.array(ics)


def layered_return(df: pd.DataFrame, q: int = 5):
    df = df.copy()
    df["grp"] = pd.qcut(df["pred"].rank(method="first"), q, labels=False)
    daily = df.groupby(["date", "grp"])[LABEL_COL].mean().unstack()
    spread = (daily[q - 1] - daily[0]).dropna()
    return daily, spread


def main() -> int:
    parser = argparse.ArgumentParser(description="训练 LGBM 因子模型")
    parser.add_argument("--data", default="research_data/dataset.parquet")
    parser.add_argument("--outdir", default="reports")
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--num-leaves", type=int, default=63)
    parser.add_argument("--min-child-samples", type=int, default=100)
    parser.add_argument("--use-raw", action="store_true",
                        help="纳入原始价格/量列（默认仅用因子, 保证跨股票可比）")
    args = parser.parse_args()

    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    data_path = pathlib.Path(args.data)
    df = load_dataset(data_path)
    print(f"读入 {data_path.name}: {len(df)} 行, "
          f"{df['symbol'].nunique()} 只, "
          f"{df['date'].nunique()} 个交易日", flush=True)

    if args.use_raw:
        features = [c for c in df.columns
                    if c not in EXCLUDE
                    and pd.api.types.is_numeric_dtype(df[c])]
    else:
        features = [c for c in FACTOR_COLS if c in df.columns]
        missing = [c for c in FACTOR_COLS if c not in df.columns]
        if missing:
            print(f"::warning::缺少因子列: {missing}")

    tr_d, va_d, te_d = split_by_date(df["date"])
    tr, va, te = (df[df["date"].isin(d)] for d in (tr_d, va_d, te_d))
    if len(tr) == 0 or len(te) == 0:
        print("::error::训练/测试集为空", file=sys.stderr)
        return 1

    model = lgb.LGBMRegressor(
        n_estimators=args.n_estimators, learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        min_child_samples=args.min_child_samples,
        subsample=0.9, colsample_bytree=0.9, n_jobs=-1, verbosity=-1,
    )
    model.fit(
        tr[features], tr[LABEL_COL],
        eval_X=va[features], eval_y=va[LABEL_COL],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )

    test_df = te.copy()
    test_df["pred"] = model.predict(te[features])

    ics = rank_ic(test_df)
    daily, spread = layered_return(test_df)

    imp = pd.Series(model.feature_importances_, index=features)
    imp = imp.sort_values(ascending=False)
    imp.to_csv(outdir / "feature_importance.csv")

    test_df[["date", "symbol", "pred", LABEL_COL]].to_csv(
        outdir / "predictions.csv", index=False)
    model.booster_.save_model(str(outdir / "model.txt"))

    report = {
        "dataset": {
            "source_file": data_path.name,
            "rows": len(df), "symbols": int(df["symbol"].nunique()),
            "date_range": [str(df["date"].min()), str(df["date"].max())],
            "features": features,
            "use_raw": args.use_raw,
        },
        "split": {
            "train": [str(tr_d[0]), str(tr_d[-1])],
            "valid": [str(va_d[0]), str(va_d[-1])] if len(va_d) else [],
            "test": [str(te_d[0]), str(te_d[-1])],
            "n_train": len(tr), "n_valid": len(va), "n_test": len(te),
        },
        "model": {
            "best_iteration": int(model.best_iteration_ or 0),
            "top10_features": imp.head(10).to_dict(),
        },
        "test_eval": {
            "rank_ic_mean": float(ics.mean()) if len(ics) else None,
            "rank_ic_ir": (float(ics.mean() / ics.std())
                           if len(ics) > 1 else None),
            "ic_positive_ratio": (float((ics > 0).mean())
                                  if len(ics) else None),
            "ic_days": int(len(ics)),
            "long_short_spread_mean": (float(spread.mean())
                                       if len(spread) else None),
        },
    }
    (outdir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    ev = report["test_eval"]
    print(f"训练完成: {len(tr)} 行训练 / {len(te)} 行测试, "
          f"特征 {len(features)} 个, 最佳迭代 {model.best_iteration_}")
    if len(ics):
        print(f"测试集 RankIC={ev['rank_ic_mean']:.4f} "
              f"ICIR={ev['rank_ic_ir']:.3f} "
              f"IC>0比例={ev['ic_positive_ratio']:.2%} "
              f"多空价差={ev['long_short_spread_mean']:.4f}")
    print(f"Top特征: {', '.join(list(imp.head(5).index))}")
    print(f"产物: {outdir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

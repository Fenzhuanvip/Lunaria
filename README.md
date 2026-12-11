# Lunaria · 编译构建 + 数据任务两用沙箱

Actions → **Build HAP** → Run workflow 手动触发编译。
当前仓库是沙箱底座（无 HAP 工程），push 自动构建已关闭以免空跑报错；
推入 HarmonyOS 工程后，把 `build.yml` 的 push 触发加回即可。

## HAP 构建

1. 把你的 HarmonyOS 工程推送到本仓库 `main` 分支
2. Actions → Build HAP → Run workflow 手动触发，可指定任意分支/tag
3. 构建完成后到 **Releases** 页面下载 `entry-default-unsigned.hap`

### 构建环境

- 容器镜像：`ghcr.io/fenzhuanvip/harmonyos-sandbox:latest`（HarmonyOS SDK，由本仓库 `Build Base Image` workflow 构建）
- 构建命令：`hvigorw assembleHap --mode module -p product=default -p buildMode=release`
- 产物：未签名 release HAP

### 工程约定

- 工程结构：标准 HarmonyOS 工程（`build-profile.json5` + `oh-package.json5` + `entry/` 模块）
- 依赖：`ohpm install --all` 自动安装
- 大二进制资源（镜像、模型等）建议不入库，构建前用脚本下载，避免仓库膨胀

## 数据任务

Actions → **Data Task** → Run workflow，手动填写参数：

| 参数 | 说明 | 示例 |
|------|------|------|
| source | `ak`=A股（akshare，免费无注册）／`yf`=美股港股（yfinance） | `ak` |
| symbols | 股票代码，逗号分隔 | `600519,000001` 或 `AAPL,0700.HK` |
| start / end | 日期范围 YYYY-MM-DD，end 留空为今天 | `2024-01-01` |

跑完后 CSV 自动发到 **Releases**（tag 以 `data-` 开头）。

本地/容器内直接跑：

```bash
pip install akshare yfinance pandas
python3 scripts/fetch_stock.py --source ak --symbols 600519,000001 --start 2024-01-01 --outdir dist
```

## 研究流水线（因子挖掘 + LGBM）

每个工作日北京 15:30 自动执行（Actions → **Research Daily**，可手动触发）：

1. `build_dataset.py`：**全市场动态股票池**（`--universe all`=全 A 剔除 ST，或 `hs300`/`zz500`/`csi1000` 成分，接口自动获取）近 3 年日线 → 分批拉取+限流指数退避 → 量价因子 → `research_data/dataset.parquet`（全市场约 5000 只，跑 2-3 小时）
2. `train_model.py`：LightGBM 预测未来 5 日收益，仅用相对因子特征（跨股票可比），按交易日 70/15/15 切分防泄漏 → RankIC / ICIR / IC>0 占比 / 5 分层多空价差
3. 产物发布：模型+报告+面板 → `research-*` Release；行情缓存打包 `cache.tar.gz` 覆盖更新到固定 `data-cache` Release（拉取被限流时兜底）

本地复现：

```bash
pip install -r research/requirements.txt
python3 research/build_dataset.py --universe all --cachedir cache --outdir research_data
python3 research/train_model.py --data research_data/dataset.parquet --outdir reports
```

小步快跑（自定义列表，分钟级）：

```bash
python3 research/build_dataset.py --symbols 600519,000001,600036 --start 2025-01-01 --cachedir cache --outdir research_data
```

因子集（`research/factor.py`）：`RET_5/RET_20`（动量）、`VOL_20`（波动率）、`VSTD_20`（量能变异）、`VROC_5`（量变）、`MA_RATIO`（均线乖离）、`AMP_20`（振幅）、`RSI_14`、`BOLL_POS`（布林位置）；标签 `RET_FWD_5`（未来 5 日收益）。改因子/加标签只改这一个文件。

> 注意：Actions runner 为 4 核 16GB 无 GPU，适合树模型（LGBM/XGB）与批量因子计算；
> 深度学习训练不实用，需 GPU 环境。

## 签名（可选，以后需要再加）

当前只产出未签名包。若需签名 HAP，在仓库 Settings → Secrets 添加
`SIGNING_CERT` / `SIGNING_KEYSTORE` / `SIGNING_KEY_ALIAS` / `SIGNING_KEY_PASSWORD` /
`SIGNING_PROFILE` / `SIGNING_STORE_PASSWORD`，并在工作流 assembleHap 后追加签名步骤。

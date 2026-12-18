# Mini Kimi K3 数据集来源、许可证与清理审计总表

> 本文件归档本项目所有已下载、已审计、已用于预训练/后训练/评测及已从服务器磁盘清理的数据集完整来源信息。完整原始审计 JSON 快照同步保存在 [dataset-provenance-archive-20261214.json](file:///Users/hawk_wu/Desktop/pretraining-a-mini-kimi-k3/train/reports/verification/dataset-provenance-archive-20261214.json)（内含 `AUDIT.json`、`SOURCE_REVIEW.json`、`alignment.json`、`SMOKE.json`、`coverage.json` 及全部 `INVENTORY.json` 摘要）。

---

## 一、10B（2,048）主预训练与 8K 长上下文续训语料（已完赛验收，原始与中间层已清理，验证分片永久保留）

* 审计基线：`prepared-v2-supplement-v2/manifests/AUDIT.json`（状态 `passed`，`train_validation_overlap = 0`，13-gram 基准去污染，tokenizer 指纹 `1732cd666e532d83bf2e6ff13888950eb517b6d2c8c2ffc542804907dd9026e8`，词表 `163,840`）。
* 预训练总池：**`28,214,510,016` 训练 tokens** + **`285,738,391` 验证 tokens**。

| 内部源名 | 上游仓库 | Revision / Commit | SPDX 许可证 | 审计训练文档数 | 审计训练 Tokens | 审计验证 Tokens | 磁盘保留状态（2026-12-14 清理后） |
|---|---|---|---|---:|---:|---:|---|
| `fineweb-edu` | `HuggingFaceFW/fineweb-edu` | `master` | ODC-By 1.0 | 4,877,509 | 5,070,590,896 | 51,059,239 | 保留 `tokenized/fineweb-edu/validation/`；原始/中间/训练分片已清 |
| `chinese-fineweb-edu` | `opencsg/chinese-fineweb-edu` | `master` | Apache-2.0 | 1,735,624 | 1,439,726,521 | 14,328,895 | 保留 `tokenized/chinese-fineweb-edu/validation/`；其余已清 |
| `cosmopedia` | `AI-ModelScope/chinese-cosmopedia` | `master` | Apache-2.0 | 1,065,326 | 1,689,844,133 | 16,643,495 | 保留 `tokenized/cosmopedia/validation/`；其余已清 |
| `dolma-body` | `modelscope/dolma` | `master` | ODC-By 1.0 | 2,255,350 | 9,008,293,636 | 91,274,652 | 保留 `tokenized/dolma-body/validation/`；其余已清 |
| `finemath` | `HuggingFaceTB/finemath` | `master` | ODC-By 1.0 | 3,401,273 | 5,237,079,424 | 52,446,358 | 保留 `tokenized/finemath/validation/`；其余已清 |
| `open-web-math` | `open-web-math/open-web-math` | `fde8ef8de2300f5e778f56261843dab89f230815` | ODC-By 1.0 | 2,280,474 | 4,480,775,152 | 45,699,021 | 保留 `tokenized/open-web-math/validation/`；其余已清 |
| `code-python`（含增补） | `HuggingFaceCode/stack-v3-train`（宽松白名单过滤）+ `Nan-Do/code-search-net-python` | `master` + `39db91866dd0f251f3b0c7f42c0f85634101df6e` | ODC-By 1.0 + Apache-2.0 | 1,204,475 | 1,288,200,254 | 14,286,731 | 保留 `tokenized/code-python/validation/`；其余已清 |

---

## 二、既有后训练（SFT / DPO / GRPO）已审计语料（保留在磁盘）

| 内部源名 | 上游仓库 | Revision / Commit | SPDX 许可证 | 角色 / 类型 | 训练文档数 | 训练 Tokens | 磁盘保留状态 |
|---|---|---|---|---|---:|---:|---|
| `openhermes`（审核子集） | `teknium/OpenHermes-2.5`（仅保留 `glaive-code-assist` 182,240 + `metamath` 56,448） | `b82037821055c377bed0d495e72e46de3bc72e84` | Apache-2.0 (Glaive) / MIT (MetaMathQA) | `sft`（代码+数学单轮） | 230,890 | 85,158,938 | **保留** `tokenized/openhermes/{train,validation}.jsonl` |
| `openassistant` | `OpenAssistant/oasst1` | `fdf72ae0827c1cda404aff25b6603abec9e3399b` | Apache-2.0 | `sft`（含多语种与旧人设，SFT v2 中降权/替换） | 50,266 | 17,380,419 | **保留** `tokenized/openassistant/{train,validation}.jsonl` |
| `openr1` | `open-r1/OpenR1-Math-220k` | `e4e141ec9dea9f8326f4d347be56105859b2bd68` | Apache-2.0 | `sft` / `grpo`（长思维链数学，留待 GRPO） | 89,452 | 494,869,953 | **保留** `tokenized/openr1/` 与 `decontaminated/openr1/`（GRPO 金标） |
| `ultrafeedback` | `argilla/ultrafeedback-binarized-preferences-cleaned` | `770076f077c4c5e298498fa32f804857f46d5134` | MIT | `preference`（DPO / RM / PPO） | 59,872 | 50,794,978 | **保留** `tokenized/ultrafeedback/{train,validation}.jsonl` |

---

## 三、方案 A 新增中英多轮 SFT v2 语料（2026-12-14 全量下载、清洗、去重、13-gram 去污染与分词审计通过）

* 准备脚本：`train/data/prepare_sft_v2.py`（SHA256 `4da441f9ee9c22f0485c0d01335d00f32942a9c075859da00f722ec7885c4aae`），完整下载/去污染/分源统计快照归档于 [sft-v2-data-audit-20261214.json](file:///Users/hawk_wu/Desktop/pretraining-a-mini-kimi-k3/train/reports/verification/sft-v2-data-audit-20261214.json)。
* 审计 manifest：`/data/mini-k3/data/sft-v2/MANIFEST.json`（schema v2 `audited`，SHA256 `30e696917b2d4bf8ba674ad0676434a2545e50de140259bf754ee00b58cc0a9e`，tokenizer 指纹 `1732cd666e532d83bf2e6ff13888950eb517b6d2c8c2ffc542804907dd9026e8`，13-gram 索引 SHA256 `8e1b0426827e05b0c2867098b59d4fba366057b40d74460e328e588ebaf15168`，全部源 `train_validation_overlap = 0`，同时实时复核并绑定既有已审计 `openhermes` 与 `ultrafeedback`）。

| 内部源名 | 上游仓库（及 ModelScope 镜像） | 上游 HF Commit（与镜像 SHA256 逐字节一致） | 核验许可证 | 审计训练文档数 | 审计训练 Tokens | 真多轮率 / 中文率 | 验证文档数 | 13-gram 去污染剔除 | 身份/复读/密钥/去重过滤 |
|---|---|---|---|---:|---:|---|---:|---:|---|
| `ultrachat_200k` | `HuggingFaceH4/ultrachat_200k` | `8049631c405ae6576f93f445c6b8166f76f5505a` | **MIT** | 206,942 | 242,723,435 | `99.99%` / `0.11%` | 23,012（官方 `test_sft`） | 497（`0.22%`） | 身份 `89`、复读 `331`、密钥 `1`、异常脚本/编码 `103` |
| `smoltalk_zh` | `opencsg/smoltalk-chinese`（13 个平衡任务子集） | `5edf5d0d7b06794755cf78b274a150a4efe1c9d4` | **Apache-2.0（OpenCSG 社区许可，同预训练 `chinese-fineweb-edu`）** | 134,618 | 111,636,184 | `70.80%` / `100.0%` | 2,785 | 999（`0.72%`） | 低分 `4,590`、非中文 `2,667`、复读 `363`、身份 `47`、密钥 `2` |
| `sharegpt_zh` | `shareAI/ShareGPT-Chinese-English-90k`（`AI-ModelScope/...`：`common_zh_70k` + `computer_zh_26k(fixed)`） | `3d4c1c60b786129304a952f78b27b2d74e1f87c2` | **Apache-2.0** | 91,089 | 63,378,035 | `65.64%` / `100.0%` | 1,860 | 353（`0.38%`） | 精确重复 `1,993`、身份 `802`、复读 `424`、空轮 `173`、密钥 `96` |

> **同期被许可证门禁否决的候选仓库**（按红线第 5 条不予下载与使用）：`YeungNLP/firefly-train-1.1M`（复核发现上游 HF 与 GitHub `yangjianxin1/Firefly` 无显式 SPDX 许可证文件，ModelScope 仓库仅为 14 字节空占位，故由上游显式 `Apache-2.0` 且与预训练同源的 `opencsg/smoltalk-chinese` 替代）、`BAAI/Infinity-Instruct`（`cc-by-sa-4.0` + gated）、`BelleGroup/multiturn_chat_0.8M`（`gpl-3.0`）、`m-a-p/COIG-CQIA`（`[More Information Needed]`）、`Mxode/Chinese-Instruct`（`cc-by-sa-4.0`）、`BAAI/COIG-PC-core`（`unknown`）。

---

## 四、曾下载但未进入训练的冗余/历史备份数据（2026-12-14 归档后已清理）

| 原磁盘路径 | 上游仓库 | Revision | 许可证 | 原体积 | 未入选原因 / 处置 |
|---|---|---|---|---:|---|
| `raw/github-code` | 早期代码增补原始分片 | `master` | 白名单子集（已合并进 `code-python`） | 54 GB | 已完成分词并完赛预训练，原始冗余清理 |
| `raw/cci-base` / `cci-cot` / `cci-extra` | `BAAI/CCI4.0-M2-{Base,CoT,Extra}-v1` | `master` | Apache-2.0 | 41.7 GB | 容量受限未进 10B 主配方，原始清理 |
| `raw/skypile` | `AI-ModelScope/SkyPile-150B` | `master` | Apache-2.0 | 4.0 GB | 由 `chinese-fineweb-edu` 替代，原始清理 |
| `raw/numinamath` / `raw/mathr` | `AI-MO/NuminaMath-CoT` / `modelscope/MathR` | `master` | Apache-2.0 | 1.3 GB | 未进主配方，原始清理 |
| `raw/culturax-original` / `starcoderdata-original` | `uonlp/CulturaX` / `bigcode/starcoderdata` | `6a8734bc` / `9fc30b57` | gated / other | 2 MB | 仅元数据清单（403 受限未入选），已清理 |
| `prepared-v2/`、`prepared-v2-supplement-v1/`、旧顶层 `converted/cleaned/deduped/decontaminated/tokenized/`、`prepared-v2-supplement-v2/{canonical,cleaned,deduped,near-deduped,decontaminated(除openr1),*-before-*,*.sqlite*}` | 历次预训练数据流水线中间层与旧版快照 | — | — | **~2.9 TB** | 10B + 8K 预训练已完赛且全部验证集/审计报告/模型断点完好，彻底清理释放磁盘 |

---

## 五、评测基准与核心资产（永久保留）

* `data/tokenizer/`（`2.7 MB`，K3 163,840 词表，fingerprint `1732cd66...026e8`）
* `data/raw/benchmarks-{piqa,arc,hellaswag,winogrande,mmlu,gsm8k,humaneval}/`（`~143 MB`）
* `data/prepared-v2-supplement-v2/benchmarks/{13grams.json.gz,heldout.jsonl}`（`67 MB`，所有新数据 13-gram 去污染基准索引）
* `data/prepared-v2-supplement-v2/manifests/*.json`（不含 5.1 GB `split-audit.sqlite`）及全部 7 个预训练源的 `tokenized/*/validation/` 分片（供持续监测预训练验证 PPL）
* `data/reports/` 及所有历史 `INVENTORY.json` 摘要已归档入本 git 仓库

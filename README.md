# Mini Kimi K3 (`mini-llm`)

> - **GitHub 代码仓库**：https://github.com/cluster1900/mini-llm
> - **Hugging Face 模型与完整权重（单文件直下，无需合并）**：https://huggingface.co/HawkWu525/Mini-Kimi-K3-1.15B-v1
> - **GitHub Release `v1.0`（分卷镜像）**：https://github.com/cluster1900/mini-llm/releases/tag/v1.0

从零构建、端到端全链路训练并验证的 **1.15B 稀疏 MoE + 混合线性/稀疏全注意力 + 多模态视觉语言模型（Mini Kimi K3 v1）**。

本项目在 **3×Tesla V100-SXM2 32GB** 消费/老一代算力环境下，完整跑通了现代大模型从 **数据源审计与 13-gram 去污染 → 10B 预训练 → 8K 长上下文扩展 → 中英双语多轮 SFT → 长度归一化 DPO → 在线可验证强化学习 GRPO → 内置 `MoonViT-V2` 视觉塔唤醒 → 冻结视觉塔合体 GRPO** 的全部工程环节，并坚持每阶段门禁短跑、KV Cache 数值等价测试与原始评测 JSON 全量归档。

---

## 核心架构亮点（Mini K3 `1.15B`）

| 规格项 | Mini K3 v1 实算 | 说明 |
| :--- | :--- | :--- |
| **总参数量 / 激活参数量** | `1,150,739,900` / `159,400,252` | 非嵌入激活参数 `75,514,172` |
| **层数与混合注意力** | 13 层 = **9 层 KDA** + **4 层门控 NoPE MLA / CSA2** | MLA 位于第 4、8、12、13 层；支持分块增量 KV Cache |
| **稀疏专家网络（Latent MoE）** | 第 0 层 Dense MLP + 第 1–12 层 **256 路由（top-6）+ 2 共享专家** | 潜在瓶颈维度 `256`，激活函数 `SiTU` |
| **残差与记忆增强** | 4 路 **mHC**（Sinkhorn 双随机流）+ **Attention Residuals** + **Engram**（第 2/8 层） | 训练期启用 **MTP** depth-1 辅助头 |
| **内置视觉编码器** | 4 层缩放 **MoonViT-V2**（`17,345,536` 参数） | 输入 `224×224` RGB → `2×2` Pixel Shuffle → `64` 视觉 tokens |
| **词表与优化器** | Kimi-K3 官方 `163,840` 词表 BPE + **逐头 Muon / AdamW 混合优化器** | 词嵌入与 LM Head 权重共享 |
| **正式交付上下文** | **8,192（8K）**（已通过无缓存/有缓存等价、5 深度 NIAH 与显存基准） | 8K 实机 FP16 推理显存仅 `5.87 GiB` |

---

## 训练谱系与实测成绩（v1 封版）

全部训练仅使用已核验 SPDX 许可证（MIT / Apache-2.0 / ODC-By）并经过 13-gram 评测集去污染的数据源，完整溯源见 [reports/DATA_PROVENANCE_REGISTRY.md](reports/DATA_PROVENANCE_REGISTRY.md)，原始评测数据位于 [reports/verification/](reports/verification/)。

```text
10B 2K 预训练 (step_038146)
  └─▶ 8K 长上下文预训练 (154.8M tok, 8K NIAH 36% → 98%)
        └─▶ SFT v2 (127K 中英多轮 / 208.5M tok)
              └─▶ DPO v2 (长度归一化 + 中英 On-Policy 负样本, 44.8K 对)
                    └─▶ 纯 RL GRPO v2 (5,040 在线采样 → mini-k3-v1-1.15b-text-8k)
                          └─▶ MoonViT-V2 Stage 1 & 2 (30.9K Apache-2.0 图文 + 30% 文本回放)
                                └─▶ 冻结视觉塔合体 GRPO (2,880 采样 → mini-k3-v1-1.15b-vl-8k)
```

| 评测维度 | 8K 预训练基座 | `mini-k3-v1-1.15b-text-8k` | **`mini-k3-v1-1.15b-vl-8k`（主交付旗舰）** |
| :--- | :---: | :---: | :---: |
| **2K / 4K / 8K 5 深度 NIAH** | `149/150 (99.3%)` | `146/150 (97.3%)` | **`150/150 (100.0%)`（全深度满分）** |
| **文本 & 多模态 10 步 KV Cache 等价** | `exact=True` | `exact=True` | **`exact=True`（多模态 `max_diff=1.8e-5`）** |
| **6 源视觉验证 `macro_val_lm`（真图 / 盲测增益）** | 未训视觉 | `3.3056` (`+0.0030`) | **`2.1657`（较全零图盲测净增益 `+0.5946`）** |
| **闭式 CLEVR 精确匹配（80 题，真图 vs 盲测）** | — | `17.5%` | **`48.8%` vs `20.0%`（`+28.7 pp`）** |
| **闭式 Visual7W 精确匹配（60 题，真图 vs 盲测）** | — | `0.0%` | **`23.3%` vs `10.0%`（`+13.3 pp`）** |
| **8 组中英多轮 EOS（贪婪 / 采样 / `rep=1.12`）** | — | `100% / 84.2% / 100%` | **`89.5% / 89.5% / 94.7%`** |
| **4 项知识基准 norm 均值（`seed=42`）** | `52.56%` | **`52.88%`** | **`52.19%`**（PIQA `66.5%` / ARC-E `54.0%` / WG `52.8%` / Hella `35.5%`） |
| **MMLU-500（raw / chat）** | `21.80% / 22.00%` | `24.20% / 22.40%` | `23.40%` / **`24.80%`（历史新高）** |
| **实机 FP16 推理显存（图文 / 8K 文本）** | `5.87 GiB` | `5.87 GiB` | **`5.28 GiB`（图）/ `5.87 GiB`（8K）** |

详细模型卡、权重 SHA256 与诚实能力边界见 [MODEL_CARD_V1.md](MODEL_CARD_V1.md)。

---

## 仓库目录结构

```text
.
├── README.md                  # 项目总览（本文件）
├── MODEL_CARD_V1.md           # Mini K3 v1 (1.15B) 正式模型卡、SHA256 与能力边界
├── TRAINING_PLAN.md           # 完整多阶段训练方案、变更日志与遥测记录
├── AGENTS.md                  # 工程与训练红线规范
├── config.py                  # Mini K3 唯一模型架构配置
├── models/                    # MiniK3ForCausalLM、KDA、MLA/CSA2、MoE、mHC、AttnRes、Engram、MTP、MoonViT
├── engine/                    # 逐头 Muon/AdamW 混合优化器、NoAuxBalancer、SpikeGuard、原子断点、调度器
├── kernels/                   # 融合 SiTU 内核
├── data/                      # 数据管道 v2（清洗、去重、13-gram 去污染、分词、SFT/DPO/VL 构造与审计单测）
├── train.py                   # 多卡 DDP 预训练与长上下文续训入口
├── sft_train.py               # 多卡 DDP 分桶 SFT 训练入口
├── dpo_train.py               # 多卡 DDP 长度归一化 DPO 训练入口
├── grpo_train.py              # 多卡 DDP 在线可验证多技能 GRPO 强化学习入口（支持 --freeze_vision）
├── vl_train.py                # 多卡 DDP MoonViT-V2 两阶段多模态训练入口
├── chat.py                    # 8K 流式终端纯文本多轮对话 CLI
├── chat_vl.py                 # MoonViT-V2 终端多模态图文问答 CLI
├── serve_demo.py              # 零外置依赖按需本地 Web UI 与 OpenAI 兼容 API 服务（文本 + 图片上传）
├── evaluate.py                # 通用基准评测（PIQA / ARC-E / WinoGrande / HellaSwag / MMLU / PPL）
├── eval_long_context.py       # 多深度大海捞针（NIAH）长上下文评测
├── eval_vl.py                 # 多模态真图 vs 全零图盲测消融、CLEVR/Visual7W 与缓存等价评测
├── benchmark_memory.py        # 理论与实机 KV Cache 显存基准
├── test_*.py                  # 架构、KV Cache 等价、训练引擎、SFT/DPO/GRPO/VL 与 Web Demo 单元测试
└── reports/                   # 数据血缘台账与各阶段原始验收 JSON
```

---

## 快速开始

### 1. 环境安装、下载权重与单元测试

```bash
pip install -r requirements.txt

# 从 Hugging Face 下载主交付统一旗舰权重（单个完整 model.pt，无需合并分卷）
hf download HawkWu525/Mini-Kimi-K3-1.15B-v1 --include "vl-8k/*" --local-dir ./weights

# 运行核心单元测试（CPU 即可）
python -m unittest -v test_architecture.py test_chat.py test_serve_demo.py \
  test_vl_train.py test_grpo_train.py test_dpo_train.py test_sft_train.py \
  test_verifiable_rewards.py test_training_engine.py
```

### 2. 终端纯文本 8K 对话

```bash
python chat.py \
  --checkpoint /data/mini-k3/releases/mini-k3-v1-1.15b-vl-8k \
  --tokenizer_model /data/mini-k3/data/tokenizer \
  --temperature 0.6 --top_p 0.9 --repetition_penalty 1.12
```

### 3. 终端多模态图文问答（`MoonViT-V2`）

```bash
python chat_vl.py \
  --checkpoint /data/mini-k3/releases/mini-k3-v1-1.15b-vl-8k \
  --tokenizer_model /data/mini-k3/data/tokenizer \
  --image /path/to/photo.jpg --prompt "请用中文描述这张图片。"
```

### 4. 按需启动本地 Web UI & OpenAI 兼容 API（支持上传图片）

```bash
# 前台按需运行（单卡约 5.5 GiB 显存，Ctrl+C 停止）
python serve_demo.py \
  --checkpoint /data/mini-k3/releases/mini-k3-v1-1.15b-vl-8k \
  --tokenizer_model /data/mini-k3/data/tokenizer \
  --host 127.0.0.1 --port 8088

# 若在远程 GPU 服务器运行，本机 SSH 端口转发后浏览器打开 http://127.0.0.1:8088
ssh -L 8088:127.0.0.1:8088 <your-gpu-host>
```

---

## 诚实说明与已知局限

1. **参数与算力物理上限**：v1 非嵌入激活参数仅 `75.5M`、预训练总预算为 `10B` tokens，在冷门世界知识、多步复杂数学与高难编程上存在固有容量天花板。
2. **视觉编码器规模**：内置 `MoonViT-V2` 为 `17.35M` 4 层小塔且仅在 `30,917` 张 `224×224` 图上从零唤醒，具备真实的场景、类别、颜色/形状/计数感知，但无法替代亿级预训练 SigLIP/CLIP 的精细 OCR 与开放世界细粒度识别。

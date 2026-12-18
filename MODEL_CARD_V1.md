# Mini Kimi K3 v1 (`1.15B`) — 封版模型卡与发布说明

> - 封版日期：`2026-12-18` · Release Tag：`v1.0`
> - **Hugging Face 模型仓库（完整单文件权重）**：https://huggingface.co/HawkWu525/Mini-Kimi-K3-1.15B-v1
> - **GitHub 代码仓库**：https://github.com/cluster1900/mini-llm
> - **GitHub Release `v1.0`（分卷镜像）**：https://github.com/cluster1900/mini-llm/releases/tag/v1.0
> - 模型架构指纹（10B 预训练期）`model_code_sha256`：`3e291ca2d6dad2efd2f36466697ced9fb1ea74e65ab8d1af8a4436b256b80c89`

---

## 1. 发布产物与 SHA256 校验（`v100`）

| 产物标识 | 服务器路径 | 大小 | `model.pt` SHA256 | 适用场景 |
| :--- | :--- | :---: | :--- | :--- |
| **`mini-k3-v1-1.15b-vl-8k`（主交付统一旗舰）** | `/data/mini-k3/releases/mini-k3-v1-1.15b-vl-8k` | `4.3 GiB` | `3060e75dde2f7dc4a8e788f49dc50e50fc7efec01f544f3954dc7cccfb9c4e95` | 8K 中英多轮对话 + `MoonViT-V2` 图文问答 + 满分 8K 长上下文检索 + 最高 MMLU chat |
| **`mini-k3-v1-1.15b-text-8k`（纯文本对齐对照）** | `/data/mini-k3/releases/mini-k3-v1-1.15b-text-8k` | `4.3 GiB` | `0b50e727a6ebe9537dd39b3ababc72cb7a84de34e45f77e17f8678460c7d260f` | 纯文本极限指令收束（贪婪/惩罚 EOS 100%）与最高 4 项基础基准（`52.88%`） |
| **8K 预训练基座（保留）** | `/data/mini-k3/checkpoints/long-context-8192-3gpu/best` | `8.9 GiB` | 见 `meta.pt` | 8K 基座续训 / 二次微调起点 |
| **10B 2K 预训练基座（保留）** | `/data/mini-k3/checkpoints/best` (`step_038146`) | `8.9 GiB` | 见 `meta.pt` | 原始 10B 基座对照 |

校验命令（`v100`）：
```bash
(cd /data/mini-k3/releases/mini-k3-v1-1.15b-vl-8k && sha256sum -c SHA256SUMS.txt)
(cd /data/mini-k3/releases/mini-k3-v1-1.15b-text-8k && sha256sum -c SHA256SUMS.txt)
```

---

## 2. 模型规格与训练谱系

- **核心结构**：`1,150,739,900` 总参数 / `159,400,252` 激活参数 / **`75,514,172` 非嵌入激活参数**；13 层（9 层 KDA 线性注意力 + 4 层门控 NoPE MLA/CSA2，第 4/8/12/13 层）、第 0 层 Dense MLP + 第 1–12 层 Latent MoE（256 路由 top-6 + 2 共享专家）、4 路 mHC、Attention Residuals、Engram（第 2/8 层）、MTP depth-1、内置 4 层缩放 `MoonViT-V2`（`17,345,536` 参数，224×224 → 64 视觉 tokens）、Kimi-K3 官方 `163,840` 词表 BPE。
- **全链路审计训练谱系（全部采用已审计且 13-gram 去污染数据集，全程 3×Tesla V100-SXM2 32GB）**：
  1. **10B 2K 预训练**（`step_038146`）→ **8K 长上下文预训练**（`154.8M` tokens，8K NIAH `36% → 98%`）
  2. **SFT v2**（4 源中英多轮 `127K` 对话 / 2 epochs / `208.5M` tokens，MIT/Apache-2.0）
  3. **DPO v2**（长度归一化 + 真实中英 On-Policy 负样本挖掘，`44,850` 对，根治冗长偏置）
  4. **纯在线 RL GRPO v2**（`5,040` 在线采样，60 题独立可验证集 `+0.5277 → +0.7883` → 封版 `mini-k3-v1-1.15b-text-8k`）
  5. **MoonViT-V2 视觉唤醒 Stage 1 & Stage 2**（6 源显式 `Apache-2.0` `30,917` 图文对 + 30% `sft-v2` 中英文本回放，零架构改动）
  6. **冻结视觉塔合体纯 RL GRPO**（`vision_max_diff = 0.0`，`2,880` 在线采样，紧锚 `kl_beta = 0.04` → 封版 **`mini-k3-v1-1.15b-vl-8k`**）

---

## 3. 全量实测验收指标

详细原始 JSON 归档：
- 统一旗舰终验：[eval-vl-grpo-3gpu-20261218.json](reports/verification/eval-vl-grpo-3gpu-20261218.json)
- 视觉两阶段对照：[eval-vl-3gpu-20261217.json](reports/verification/eval-vl-3gpu-20261217.json)
- 纯文本 GRPO 终验：[eval-grpo-3gpu-20261217.json](reports/verification/eval-grpo-3gpu-20261217.json)
- 完整数据血缘与许可台账：[DATA_PROVENANCE_REGISTRY.md](reports/DATA_PROVENANCE_REGISTRY.md)

| 评测维度 | 8K 预训练基座 | `mini-k3-v1-1.15b-text-8k` | **`mini-k3-v1-1.15b-vl-8k`（主交付）** |
| :--- | :---: | :---: | :---: |
| **红线第 8 条：2K / 4K / 8K 5 深度 NIAH** | `149/150 (99.3%)` | `146/150 (97.3%)` | **`150/150 (100.0%)`（全深度满分）** |
| **文本 & 多模态 KV Cache 10 步等价性** | `exact=True` | `exact=True` | **`exact=True`（多模态 `max_diff=1.8e-5`）** |
| **实机 FP16 推理峰值显存（8K / 224² 图）** | `5.87 / 5.96 GiB` | `5.87 / 5.96 GiB` | **`5.28 / 5.54 GiB`（图） / `5.87 GiB`（8K）** |
| **6 源独立视觉 `macro_val_lm`（真图 / 盲测增益）** | 未训视觉 | `3.3056` (`+0.0030`) | **`2.1657`（净视觉增益 `+0.5946`）** |
| **闭式 CLEVR 精确匹配（80 题，真图 vs 盲测）** | — | `17.5%` | **`48.8%` vs `20.0%`（`+28.7 pp`）** |
| **闭式 Visual7W 精确匹配（60 题，真图 vs 盲测）** | — | `0.0%` | **`23.3%` vs `10.0%`（`+13.3 pp`）** |
| **8 组中英多轮 EOS（贪婪 / 默认采样 / `rep=1.12`）** | — | `100% / 84.2% / 100%` | **`89.5% / 89.5% / 94.7%`** |
| **60 题独立可验证奖励（`greedy rep=1.0`）** | — | **`+0.7883`** | **`+0.5310`**（较 VL Stage 2 `+0.2277`） |
| **4 项知识基准 norm 均值（`seed=42`）** | `52.56%` | **`52.88%`** | **`52.19%`**（PIQA `66.5%` / ARC-E `54.0%` / WG `52.8%` / Hella `35.5%`） |
| **MMLU-500（raw / chat）** | `21.80% / 22.00%` | `24.20% / 22.40%` | `23.40%` / **`24.80%`（历史新高）** |
| **预训练验证 PPL（2K / 4K / 8K）** | `14.37 / 13.77 / 13.22` | `17.10 / 16.46 / 15.97` | **`16.89 / 16.21 / 15.75`** |

---

## 4. 快速使用（`v100`）

### 4.1 交互式纯文本 8K 终端对话（[chat.py](chat.py)）
```bash
cd /data/mini-k3/project
CUDA_VISIBLE_DEVICES=0 /data/mini-k3/venv/bin/python chat.py \
  --checkpoint /data/mini-k3/releases/mini-k3-v1-1.15b-vl-8k \
  --tokenizer_model /data/mini-k3/data/tokenizer \
  --temperature 0.6 --top_p 0.9 --repetition_penalty 1.12
```

### 4.2 多模态图文问答 CLI（[chat_vl.py](chat_vl.py)）
```bash
cd /data/mini-k3/project
CUDA_VISIBLE_DEVICES=0 /data/mini-k3/venv/bin/python chat_vl.py \
  --checkpoint /data/mini-k3/releases/mini-k3-v1-1.15b-vl-8k \
  --image /path/to/photo.jpg --prompt "请用中文描述这张图片。"
```

### 4.3 按需本地 Web UI 与 OpenAI 兼容 API（[serve_demo.py](serve_demo.py)）
```bash
# 在 v100 前台按需启动（Ctrl+C 退出，不驻留系统服务）
cd /data/mini-k3/project
CUDA_VISIBLE_DEVICES=0 /data/mini-k3/venv/bin/python serve_demo.py \
  --checkpoint /data/mini-k3/releases/mini-k3-v1-1.15b-vl-8k --port 8088

# 本机 Mac 建立 SSH 端口转发后浏览器访问 http://127.0.0.1:8088
ssh -L 8088:127.0.0.1:8088 v100
```

---

## 5. 诚实能力边界与 v2 演进方向

1. **知识与复杂推理天花板**：v1 非嵌入激活仅 `75.5M`、预训练总预算 `10B` tokens，因此在开放世界冷门事实、多步复杂数学与高难代码上存在物理容量上限（MMLU 仍接近 25% 区间）。
2. **视觉细粒度与 OCR 上限**：内置 `MoonViT-V2` 为 `17.35M` 4 层小编码器，且仅在 `30,917` 张 `224×224` 图上从零唤醒，具备真实的场景/类别/颜色/形状/计数感知，但无法替代亿级图文预训练编码器（SigLIP/CLIP）的精细 OCR 与开放世界物体识别。
3. **官方支持上下文**：正式交付并 100% 通过红线第 8 条验收的长度为 **`8,192`（8K）**；16K 仅完成实验探针（NIAH 54%），不作为 v1 正式能力承诺。
4. **推荐 Mini K3 v2 方向**：提升非嵌入激活至 `300–350M`、接入预训练 SigLIP 视觉编码器，并引入 30B 教师模型离线 Top-32 Logit 蒸馏。

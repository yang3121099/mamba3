# Mamba-3 训练指南

## 一、Mamba 架构原理概述

### 1.1 SSM（状态空间模型）基础

Mamba 基于**选择性状态空间模型 (Selective SSM)**，其核心来自控制论中的连续状态方程：

```
h'(t) = A·h(t) + B·x(t)     # 状态更新: A 控制记忆衰减, B 控制输入门
y(t)  = C·h(t) + D·x(t)     # 输出: C 控制读出, D 是跳跃连接
```

离散化后变为递归形式（类似 RNN），但可以展开为并行计算：
- **训练时**: 通过 chunk 并行化，复杂度 O(L)
- **推理时**: 逐步递归，每步 O(1)，无需 KV Cache 随序列增长

### 1.2 Mamba 系列演进

| 版本 | 核心创新 | 论文 |
|------|---------|------|
| Mamba-1 | 选择性 SSM（A/B/C 数据依赖） | [arXiv:2312.00752](https://arxiv.org/abs/2312.00752) |
| Mamba-2 | 结构化状态空间对偶 (SSD)，利用 Tensor Core | [arXiv:2405.21060](https://arxiv.org/abs/2405.21060) |
| Mamba-3 | 推理优先: 复数状态+RoPE, 梯形离散化, MIMO | [arXiv:2603.15569](https://arxiv.org/abs/2603.15569) |

### 1.3 Mamba-3 的三大改进

**1) 指数梯形离散化 (Exponential-Trapezoidal)**
- 形式化了 Mamba-1/2 的启发式离散化（"指数欧拉"方法）
- 引入更强表达力的"指数梯形"方法，通过 sigmoid 门控的 `trap` 参数控制
- 参考代码: `mamba_ssm/modules/mamba3.py` 中 `ADT = _A * DT`

**2) 复数值状态 / 数据相关 RoPE**
- 将 SSM 状态视为复数，等价于对 B/C 施加数据相关的旋转位置编码
- 通过 `rope_fraction` (0.5 或 1.0) 控制旋转维度比例
- 改善了状态追踪能力 (state tracking)

**3) MIMO（多输入多输出）**
- 传统: 外积更新状态（SISO, Single-Input-Single-Output）
- Mamba-3: 矩阵乘法更新（MIMO），解码时 FLOP 效率更高
- `mimo_rank=4` 控制表达力与效率的平衡
- 1.5B 规模下比 Gated DeltaNet 提升 1.8 个百分点

## 二、获取 Mamba 模型

### 方案 A: 官方预训练模型

```python
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

# Mamba-1 模型（在 Pile 数据集上训练 300B tokens）
model = MambaLMHeadModel.from_pretrained(
    "state-spaces/mamba-2.8b",
    device="cuda",
    dtype=torch.float16
)

# Mamba-2 模型
model = MambaLMHeadModel.from_pretrained(
    "state-spaces/mamba2-2.7b",
    device="cuda",
    dtype=torch.float16
)
```

可用模型列表（HuggingFace state-spaces 组织）:
- Mamba-1: `mamba-130m`, `mamba-370m`, `mamba-790m`, `mamba-1.4b`, `mamba-2.8b`
- Mamba-2: `mamba2-130m`, `mamba2-370m`, `mamba2-780m`, `mamba2-1.3b`, `mamba2-2.7b`
- 混合: `mamba2attn-2.7b` (Mamba-2 + Attention 混合)

> **注意**: Mamba-3 预训练权重目前尚未公开发布。

### 方案 B: 从 Transformer 蒸馏

推荐使用 [MambaInLlama](https://github.com/jxiw/MambaInLlama) 项目:

```bash
git clone https://github.com/jxiw/MambaInLlama
cd MambaInLlama
pip install -r requirements.txt

# 可用蒸馏模型:
# - Hybrid Mamba2 3B (从 LLaMA-3.1-8B-Instruct 蒸馏)
# - R1 distill 1B 数学推理模型
```

蒸馏原理:
1. 复用 Transformer 的线性投影权重（QKV → Mamba 的 B/C/x）
2. 替换注意力层为 Mamba 块
3. 用教师模型的 logits 做知识蒸馏微调
4. 通常保留 25% 注意力层做混合架构

### 方案 C: 从头训练

见下文训练脚本示例。

## 三、训练注意事项

### 3.1 精度要求（关键！）

SSM 对数值精度非常敏感。**必须**:
- 参数存储用 fp32（AMP 模式）
- 计算时 cast 到 bf16/fp16
- **不要**用 DeepSpeed fp16 模式存储参数

```python
# 正确: 使用 PyTorch AMP
scaler = torch.cuda.amp.GradScaler()
with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    output = model(input_ids)
    loss = criterion(output.logits, labels)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

### 3.2 初始化

Mamba-3 中有特殊初始化:
- `dt_bias`: 在 [dt_min, dt_max] 范围内对数均匀采样
- `B_bias`, `C_bias`: 初始化为全 1
- `D`: 初始化为全 1（跳跃连接）
- 标记 `_no_weight_decay = True` 的参数不应使用 weight decay

### 3.3 超参数建议

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| `d_state` | 64 或 128 | 状态维度。Mamba-3 用一半状态即可达到 Mamba-2 同等效果 |
| `expand` | 2 | 内部维度扩展倍数 |
| `headdim` | 64 | 每个头的维度 |
| `rope_fraction` | 0.5 | RoPE 覆盖的状态维度比例 |
| `chunk_size` | 64 (SISO), 64/mimo_rank (MIMO) | 分块大小 |
| `is_mimo` | False/True | 是否启用 MIMO |
| `mimo_rank` | 4 | MIMO 秩 |
| `dt_min` | 0.001 | 最小时间步 |
| `dt_max` | 0.1 | 最大时间步 |

### 3.4 模型规模参考

| 参数量 | n_layer | d_model | 说明 |
|--------|---------|---------|------|
| 130M | 24×2=48 | 768 | Mamba 层数是 Transformer 的 2 倍 |
| 370M | 48×2=96 | 1024 | |
| 790M | 48×2=96 | 1536 | |
| 1.4B | 48×2=96 | 2048 | |
| 2.8B | 64×2=128 | 2560 | |

> Mamba 每个"层"只有 mixer（无 MLP 时），所以需要 2 倍层数才和 Transformer（MHA+MLP）参数量相当。
> 如果设置 `d_intermediate > 0`，则每层包含 mixer + GatedMLP，层数与 Transformer 1:1 对应。

## 四、参考资源

- [Mamba 论文](https://arxiv.org/abs/2312.00752)
- [Mamba-2 论文](https://arxiv.org/abs/2405.21060)
- [Mamba-3 论文](https://arxiv.org/abs/2603.15569)
- [官方仓库](https://github.com/state-spaces/mamba)
- [HuggingFace 模型](https://huggingface.co/state-spaces)
- [MambaInLlama 蒸馏](https://github.com/jxiw/MambaInLlama)
- [NVIDIA Nemotron-H](https://research.nvidia.com/labs/adlr/nemotronh/)

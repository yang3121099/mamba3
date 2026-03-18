#!/usr/bin/env python3
"""
Transformer → Mamba 蒸馏/转换参考脚本

这个脚本演示了如何从 Transformer 模型（如 Qwen3/LLaMA3）蒸馏到 Mamba 模型。
基于 "The Mamba in the Llama" (NeurIPS 2024) 的方法论。

核心思路:
1. 加载预训练 Transformer 作为教师模型
2. 初始化 Mamba 学生模型，复用兼容的权重
3. 用教师模型的 logits 做知识蒸馏

使用方法:
  # 从 Qwen3-1.5B 蒸馏
  python examples/convert_transformer_to_mamba.py \
      --teacher_model Qwen/Qwen3-1.5B \
      --d_model 1536 --n_layer 28

  # 从 LLaMA-3.2-1B 蒸馏
  python examples/convert_transformer_to_mamba.py \
      --teacher_model meta-llama/Llama-3.2-1B \
      --d_model 2048 --n_layer 16

注意:
  - 这是一个参考实现，展示基本方法论
  - 生产级蒸馏请参考: https://github.com/jxiw/MambaInLlama
  - 完整蒸馏通常需要数十亿 token 的训练数据
"""

import argparse
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.modules.mamba3 import Mamba3
from mamba_ssm.modules.block import Block
from mamba_ssm.modules.mlp import GatedMLP

try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm
except ImportError:
    from torch.nn import LayerNorm as RMSNorm

from functools import partial


# ============================================================
# 权重复用: Transformer → Mamba
# ============================================================

def transfer_embedding_weights(teacher_model, student_model):
    """
    复用 Transformer 的 embedding 和 lm_head 权重。
    这些层在两种架构中是相同的。
    """
    # Embedding
    teacher_embed = teacher_model.model.embed_tokens.weight
    student_embed = student_model.embedding.weight

    # 处理 vocab size 不匹配的情况
    min_vocab = min(teacher_embed.shape[0], student_embed.shape[0])
    min_dim = min(teacher_embed.shape[1], student_embed.shape[1])

    with torch.no_grad():
        student_model.embedding.weight[:min_vocab, :min_dim] = \
            teacher_embed[:min_vocab, :min_dim].clone()

    print(f"Transferred embedding: {min_vocab} tokens, {min_dim} dims")
    return student_model


def transfer_norm_weights(teacher_layer, student_block):
    """复用 LayerNorm / RMSNorm 权重"""
    # 输入 norm
    teacher_norm = teacher_layer.input_layernorm
    student_norm = student_block.norm

    min_dim = min(teacher_norm.weight.shape[0], student_norm.weight.shape[0])
    with torch.no_grad():
        student_norm.weight[:min_dim] = teacher_norm.weight[:min_dim].clone()


def initialize_mamba_from_attention(teacher_attn, student_mamba, d_model):
    """
    用 Transformer 注意力层的 QKV 权重初始化 Mamba 的 in_proj。

    映射关系:
    - Q_proj → C 投影部分（用于读出状态）
    - K_proj → B 投影部分（用于写入状态）
    - V_proj → x 投影部分（用于值通道）
    - O_proj → out_proj（输出投影）

    注意: 维度可能不完全匹配，需要截断或填充。
    """
    print(f"  Attention dims: q={teacher_attn.q_proj.weight.shape}, "
          f"k={teacher_attn.k_proj.weight.shape}, "
          f"v={teacher_attn.v_proj.weight.shape}")
    print(f"  Mamba in_proj: {student_mamba.in_proj.weight.shape}")

    # out_proj 权重复用
    teacher_o = teacher_attn.o_proj.weight  # (d_model, d_inner)
    student_o = student_mamba.out_proj.weight  # (d_model, d_inner)

    min_out_d = min(teacher_o.shape[0], student_o.shape[0])
    min_out_inner = min(teacher_o.shape[1], student_o.shape[1])

    with torch.no_grad():
        student_mamba.out_proj.weight[:min_out_d, :min_out_inner] = \
            teacher_o[:min_out_d, :min_out_inner].clone()

    print(f"  Transferred out_proj: ({min_out_d}, {min_out_inner})")


# ============================================================
# 蒸馏训练
# ============================================================

class DistillationLoss(nn.Module):
    """知识蒸馏损失: KL 散度 + 硬标签交叉熵"""

    def __init__(self, temperature=2.0, alpha=0.5):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha

    def forward(self, student_logits, teacher_logits, labels):
        """
        Args:
            student_logits: (B, L, V) 学生模型输出
            teacher_logits: (B, L, V) 教师模型输出
            labels: (B, L) 真实标签
        """
        # 软标签 KL 散度
        T = self.temperature
        student_log_probs = F.log_softmax(student_logits / T, dim=-1)
        teacher_probs = F.softmax(teacher_logits / T, dim=-1)
        kl_loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (T * T)

        # 硬标签交叉熵
        shift_logits = student_logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        ce_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )

        return self.alpha * kl_loss + (1 - self.alpha) * ce_loss


def build_student_model(args, vocab_size, device):
    """构建 Mamba-3 学生模型"""
    from examples.train_mamba3 import Mamba3LM

    ssm_cfg = {
        "d_state": args.d_state,
        "expand": args.expand,
        "headdim": args.headdim,
        "rope_fraction": 0.5,
        "is_mimo": args.is_mimo,
        "mimo_rank": args.mimo_rank,
    }

    config = MambaConfig(
        d_model=args.d_model,
        d_intermediate=args.d_intermediate,
        n_layer=args.n_layer,
        vocab_size=vocab_size,
        rms_norm=True,
        residual_in_fp32=True,
        fused_add_norm=True,
        pad_vocab_size_multiple=8,
        tie_embeddings=True,
    )

    model = Mamba3LM(config, ssm_cfg=ssm_cfg, device=device, dtype=torch.float32)
    return model


@torch.no_grad()
def get_teacher_logits(teacher_model, input_ids):
    """获取教师模型的 logits（不计算梯度）"""
    teacher_model.eval()
    outputs = teacher_model(input_ids)
    return outputs.logits.detach()


def distill(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading teacher model: {args.teacher_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model)
    teacher_model = AutoModelForCausalLM.from_pretrained(
        args.teacher_model,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad_(False)

    vocab_size = teacher_model.config.vocab_size
    print(f"Teacher vocab size: {vocab_size}")

    print("Building student Mamba-3 model...")
    student_model = build_student_model(args, vocab_size, device)

    n_teacher_params = sum(p.numel() for p in teacher_model.parameters())
    n_student_params = sum(p.numel() for p in student_model.parameters())
    print(f"Teacher params: {n_teacher_params / 1e6:.1f}M")
    print(f"Student params: {n_student_params / 1e6:.1f}M")
    print(f"Compression ratio: {n_teacher_params / n_student_params:.2f}x")

    # 权重迁移
    print("Transferring compatible weights...")
    transfer_embedding_weights(teacher_model, student_model)

    # 蒸馏训练
    criterion = DistillationLoss(temperature=args.temperature, alpha=args.alpha)
    optimizer = torch.optim.AdamW(
        student_model.parameters(),
        lr=args.learning_rate,
        weight_decay=0.1,
        betas=(0.9, 0.95),
    )

    print(f"\nDistillation setup complete.")
    print(f"Temperature: {args.temperature}, Alpha: {args.alpha}")
    print(f"To run full distillation, prepare a large dataset and extend the training loop.")
    print(f"\nFor production-grade distillation, see:")
    print(f"  https://github.com/jxiw/MambaInLlama")
    print(f"  https://research.nvidia.com/labs/adlr/nemotronh/")

    # 示例: 用随机数据演示一个蒸馏 step
    print("\n--- Demo: Single distillation step ---")
    dummy_input = torch.randint(0, vocab_size, (1, 128), device=device)

    teacher_logits = get_teacher_logits(teacher_model, dummy_input)

    student_model.train()
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        student_logits, _ = student_model(dummy_input)
        # 截断到相同 vocab size
        min_v = min(student_logits.shape[-1], teacher_logits.shape[-1])
        loss = criterion(
            student_logits[..., :min_v],
            teacher_logits[..., :min_v],
            dummy_input,
        )

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    print(f"Demo loss: {loss.item():.4f}")
    print("Distillation demo complete!")


def main():
    parser = argparse.ArgumentParser(description="Distill Transformer to Mamba-3")

    # 教师模型
    parser.add_argument("--teacher_model", type=str, required=True,
                        help="HuggingFace model name (e.g., Qwen/Qwen3-1.5B)")

    # 学生模型参数
    parser.add_argument("--d_model", type=int, default=1536)
    parser.add_argument("--n_layer", type=int, default=28)
    parser.add_argument("--d_intermediate", type=int, default=0)
    parser.add_argument("--d_state", type=int, default=128)
    parser.add_argument("--expand", type=int, default=2)
    parser.add_argument("--headdim", type=int, default=64)
    parser.add_argument("--is_mimo", action="store_true")
    parser.add_argument("--mimo_rank", type=int, default=4)

    # 蒸馏参数
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Weight for KL loss (1-alpha for CE loss)")
    parser.add_argument("--learning_rate", type=float, default=1e-4)

    args = parser.parse_args()
    distill(args)


if __name__ == "__main__":
    main()

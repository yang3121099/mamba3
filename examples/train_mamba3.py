#!/usr/bin/env python3
"""
Mamba-3 训练示例脚本

使用方法:
  # 单 GPU 训练小型模型
  python examples/train_mamba3.py --d_model 768 --n_layer 24 --batch_size 4

  # 使用 torchrun 多 GPU 训练
  torchrun --nproc_per_node=4 examples/train_mamba3.py \
      --d_model 2048 --n_layer 48 --batch_size 2 --gradient_accumulation_steps 8

  # 训练 MIMO 变体
  python examples/train_mamba3.py --d_model 768 --n_layer 24 --is_mimo --mimo_rank 4

依赖:
  pip install mamba-ssm datasets transformers torch --no-build-isolation
"""

import argparse
import math
import os
import time

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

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
# 模型构建
# ============================================================

def create_mamba3_block(
    d_model,
    d_intermediate=0,
    ssm_cfg=None,
    layer_idx=None,
    device=None,
    dtype=None,
):
    """创建一个 Mamba-3 Block (mixer + optional MLP)"""
    if ssm_cfg is None:
        ssm_cfg = {}
    factory_kwargs = {"device": device, "dtype": dtype}

    mixer_cls = partial(Mamba3, layer_idx=layer_idx, **ssm_cfg, **factory_kwargs)
    norm_cls = partial(RMSNorm, eps=1e-5, **factory_kwargs)

    if d_intermediate == 0:
        mlp_cls = nn.Identity
    else:
        mlp_cls = partial(
            GatedMLP,
            hidden_features=d_intermediate,
            out_features=d_model,
            **factory_kwargs,
        )

    block = Block(
        d_model,
        mixer_cls,
        mlp_cls,
        norm_cls=norm_cls,
        fused_add_norm=True,
        residual_in_fp32=True,
    )
    block.layer_idx = layer_idx
    return block


class Mamba3LM(nn.Module):
    """简单的 Mamba-3 语言模型"""

    def __init__(self, config, ssm_cfg=None, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.config = config

        vocab_size = config.vocab_size
        if vocab_size % config.pad_vocab_size_multiple != 0:
            vocab_size += config.pad_vocab_size_multiple - (
                vocab_size % config.pad_vocab_size_multiple
            )
        self.vocab_size = vocab_size

        self.embedding = nn.Embedding(vocab_size, config.d_model, **factory_kwargs)

        self.layers = nn.ModuleList(
            [
                create_mamba3_block(
                    d_model=config.d_model,
                    d_intermediate=config.d_intermediate,
                    ssm_cfg=ssm_cfg or {},
                    layer_idx=i,
                    **factory_kwargs,
                )
                for i in range(config.n_layer)
            ]
        )

        self.norm_f = RMSNorm(config.d_model, eps=1e-5, **factory_kwargs)
        self.lm_head = nn.Linear(config.d_model, vocab_size, bias=False, **factory_kwargs)

        if config.tie_embeddings:
            self.lm_head.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.embedding.weight, std=0.02)

    def forward(self, input_ids, labels=None):
        hidden_states = self.embedding(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(hidden_states, residual)
        # 最终 norm
        if residual is not None:
            hidden_states = hidden_states + residual
        hidden_states = self.norm_f(hidden_states.to(dtype=self.norm_f.weight.dtype))

        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return logits, loss


# ============================================================
# 数据加载
# ============================================================

def get_dataloader(tokenizer_name, seq_len, batch_size, split="train", rank=0, world_size=1):
    """加载数据集并创建 DataLoader"""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 使用小数据集做示例，实际训练请换成更大的数据集
    dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split=split)

    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=seq_len + 1,
            padding="max_length",
            return_tensors="np",
        )

    tokenized = dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=dataset.column_names,
        num_proc=4,
    )
    tokenized.set_format("torch")

    # 过滤掉太短的样本
    tokenized = tokenized.filter(lambda x: x["input_ids"].sum() > 0)

    sampler = DistributedSampler(tokenized, num_replicas=world_size, rank=rank) if world_size > 1 else None
    dataloader = DataLoader(
        tokenized,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        drop_last=True,
        num_workers=2,
        pin_memory=True,
    )
    return dataloader, tokenizer


# ============================================================
# 训练循环
# ============================================================

def train(args):
    # 分布式初始化
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_distributed = world_size > 1

    if is_distributed:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}")
    is_main = local_rank == 0

    # 构建 SSM 配置
    ssm_cfg = {
        "d_state": args.d_state,
        "expand": args.expand,
        "headdim": args.headdim,
        "rope_fraction": args.rope_fraction,
        "is_mimo": args.is_mimo,
        "mimo_rank": args.mimo_rank,
        "chunk_size": args.chunk_size,
    }

    # 构建模型配置
    config = MambaConfig(
        d_model=args.d_model,
        d_intermediate=args.d_intermediate,
        n_layer=args.n_layer,
        vocab_size=args.vocab_size,
        rms_norm=True,
        residual_in_fp32=True,
        fused_add_norm=True,
        pad_vocab_size_multiple=8,
        tie_embeddings=True,
    )

    if is_main:
        print(f"Model config: d_model={args.d_model}, n_layer={args.n_layer}")
        print(f"SSM config: {ssm_cfg}")

    # 创建模型
    model = Mamba3LM(config, ssm_cfg=ssm_cfg, device=device, dtype=torch.float32)

    n_params = sum(p.numel() for p in model.parameters())
    if is_main:
        print(f"Model parameters: {n_params / 1e6:.1f}M")

    if is_distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank]
        )

    # 优化器: 区分需要 weight decay 的参数
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if hasattr(param, "_no_weight_decay") and param._no_weight_decay:
            no_decay_params.append(param)
        elif param.ndim < 2:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.learning_rate,
        betas=(0.9, 0.95),
    )

    # 学习率调度: warmup + cosine decay
    def lr_lambda(step):
        if step < args.warmup_steps:
            return step / max(1, args.warmup_steps)
        progress = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 数据加载
    if is_main:
        print("Loading dataset...")
    dataloader, tokenizer = get_dataloader(
        args.tokenizer,
        args.seq_len,
        args.batch_size,
        rank=local_rank,
        world_size=world_size,
    )
    config.vocab_size = max(config.vocab_size, tokenizer.vocab_size)

    # GradScaler for AMP (关键: SSM 需要 fp32 参数 + bf16 计算)
    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)

    # 训练循环
    if is_main:
        print(f"Starting training for {args.max_steps} steps...")

    model.train()
    global_step = 0
    total_loss = 0.0
    log_interval = 10
    start_time = time.time()

    while global_step < args.max_steps:
        for batch in dataloader:
            if global_step >= args.max_steps:
                break

            input_ids = batch["input_ids"][:, :-1].to(device)
            labels = batch["input_ids"][:, 1:].to(device)

            # Forward with AMP
            with torch.cuda.amp.autocast(
                enabled=args.use_amp,
                dtype=torch.bfloat16 if args.bf16 else torch.float16,
            ):
                logits, loss = model(input_ids, labels=labels)

            loss = loss / args.gradient_accumulation_steps

            # Backward
            scaler.scale(loss).backward()

            if (global_step + 1) % args.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            total_loss += loss.item() * args.gradient_accumulation_steps
            global_step += 1

            # Logging
            if is_main and global_step % log_interval == 0:
                avg_loss = total_loss / log_interval
                elapsed = time.time() - start_time
                tokens_per_sec = (
                    log_interval * args.batch_size * args.seq_len * world_size / elapsed
                )
                lr = scheduler.get_last_lr()[0]
                print(
                    f"Step {global_step}/{args.max_steps} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"LR: {lr:.2e} | "
                    f"Tokens/s: {tokens_per_sec:.0f}"
                )
                total_loss = 0.0
                start_time = time.time()

            # Save checkpoint
            if is_main and global_step % args.save_every == 0:
                save_dir = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                os.makedirs(save_dir, exist_ok=True)
                state = model.module.state_dict() if is_distributed else model.state_dict()
                torch.save(
                    {"model": state, "optimizer": optimizer.state_dict(), "step": global_step},
                    os.path.join(save_dir, "model.pt"),
                )
                print(f"Saved checkpoint to {save_dir}")

    if is_main:
        print("Training complete!")

    if is_distributed:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Train Mamba-3 Language Model")

    # 模型参数
    parser.add_argument("--d_model", type=int, default=768)
    parser.add_argument("--n_layer", type=int, default=24)
    parser.add_argument("--d_intermediate", type=int, default=0,
                        help="MLP intermediate dim. 0 = no MLP (pure mixer)")
    parser.add_argument("--vocab_size", type=int, default=50277)

    # Mamba-3 SSM 参数
    parser.add_argument("--d_state", type=int, default=128)
    parser.add_argument("--expand", type=int, default=2)
    parser.add_argument("--headdim", type=int, default=64)
    parser.add_argument("--rope_fraction", type=float, default=0.5)
    parser.add_argument("--is_mimo", action="store_true", help="Enable MIMO mode")
    parser.add_argument("--mimo_rank", type=int, default=4)
    parser.add_argument("--chunk_size", type=int, default=64)

    # 训练参数
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=10000)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)

    # 精度
    parser.add_argument("--use_amp", action="store_true", default=True)
    parser.add_argument("--bf16", action="store_true", default=True,
                        help="Use bfloat16 (recommended for Mamba)")

    # 输出
    parser.add_argument("--output_dir", type=str, default="./mamba3_output")
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--tokenizer", type=str, default="EleutherAI/gpt-neox-20b")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()

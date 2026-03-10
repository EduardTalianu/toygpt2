from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from bpe_tokenizer import encode_file_with_bpe, load_or_train_bpe_tokenizer
from model import MindConfig, MindTransformer

try:
    from datasets import load_dataset
except ImportError:  # pragma: no cover
    load_dataset = None

try:
    from transformers import AutoTokenizer
except ImportError:  # pragma: no cover
    AutoTokenizer = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stable v24h training.")
    p.add_argument("--text", type=str, default="")
    p.add_argument("--dataset-format", type=str, default="hf-stream", choices=["auto", "bpe", "nanogpt-bin", "hf-stream"])
    p.add_argument("--train-bin", type=str, default="")
    p.add_argument("--val-bin", type=str, default="")
    p.add_argument("--tokenizer-path", type=str, default="bpe_32k.json")
    p.add_argument("--tokenizer-mode", type=str, default="hf-auto", choices=["auto", "bpe", "hf-auto"])
    p.add_argument("--tokenizer-name", type=str, default="gpt2")
    p.add_argument("--tokenizer-revision", type=str, default="")
    p.add_argument(
        "--hf-token",
        type=str,
        default=os.environ.get("HF_TOKEN", os.environ.get("HUGGINGFACE_HUB_TOKEN", "")),
        help="Optional Hugging Face token. Defaults to HF_TOKEN/HUGGINGFACE_HUB_TOKEN from the environment.",
    )
    p.add_argument("--tokenizer-vocab-size", type=int, default=32000)
    p.add_argument("--tokenizer-min-frequency", type=int, default=2)
    p.add_argument("--tokenizer-special-tokens", type=str, default="<|endoftext|>,<|pad|>,<|unk|>")
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument("--resume-optimizer", action="store_true")
    p.add_argument("--steps", "--max-iters", dest="steps", type=int, default=100000)
    p.add_argument("--stop-loss", type=float, default=-1.0)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--seq-len", "--block-size", dest="seq_len", type=int, default=256)
    p.add_argument("--gradient-accumulation-steps", type=int, default=32)
    p.add_argument("--lr", "--learning-rate", dest="lr", type=float, default=3e-4)
    p.add_argument("--lr-schedule", type=str, default="cosine", choices=["constant", "cosine"])
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--min-lr-ratio", type=float, default=0.2)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--adamw-beta1", type=float, default=0.9)
    p.add_argument("--adamw-beta2", type=float, default=0.95)
    p.add_argument("--adamw-eps", type=float, default=1e-8)
    p.add_argument("--adamw-fused", type=str, default="auto", choices=["auto", "on", "off"])
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--amp", type=str, default="auto", choices=["auto", "none", "bf16", "fp16"])
    p.add_argument("--compile", type=str, default="off", choices=["off", "on"])
    p.add_argument("--eval-every", "--eval-interval", dest="eval_every", type=int, default=100)
    p.add_argument("--eval-batches", type=int, default=10)
    p.add_argument("--eval-train", action="store_true")
    p.add_argument("--val-frac", type=float, default=0.01)
    p.add_argument("--log-every", "--log-interval", dest="log_every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--monitor-csv", type=str, default="checkpoint_117m_step10k_metrics.csv")
    p.add_argument("--status-json", type=str, default="checkpoint_117m_step10k_status.json")
    p.add_argument("--best-out", type=str, default="checkpoint_117m_step10k_best.pt")
    p.add_argument("--out", type=str, default="checkpoint_117m_step10k.pt")
    p.add_argument("--device", type=str, default="cuda", choices=["auto", "cpu", "cuda"])
    p.add_argument("--seed", type=int, default=31415)
    p.add_argument("--dropout", type=float, default=-1.0)
    p.add_argument("--moe-aux-weight", type=float, default=0.002)
    p.add_argument("--moe-aux-weight-peak", type=float, default=0.01)
    p.add_argument("--moe-router-jitter-peak", type=float, default=0.15)
    p.add_argument("--moe-explore-frac", type=float, default=0.3)
    p.add_argument("--router-z-loss-weight", type=float, default=0.01)
    p.add_argument("--moe-top-layers-override", type=int, default=6)
    p.add_argument("--ablate-planner", action="store_true")
    p.add_argument("--ablate-moe", action="store_true")
    p.add_argument("--qstar-value-weight", type=float, default=0.02)
    p.add_argument("--qstar-policy-weight", type=float, default=0.03)
    p.add_argument("--qstar-policy-topk", type=int, default=4)
    p.add_argument("--qstar-policy-temp", type=float, default=0.7)
    p.add_argument("--qstar-policy-prob", type=float, default=0.3)
    p.add_argument("--qvalue-ce-modulation", type=float, default=1.0)
    p.add_argument("--planner-ce-weight", type=float, default=0.05)
    p.add_argument("--planner-gate-loss-weight", type=float, default=0.02)
    p.add_argument("--nanogpt-compare", action="store_true")
    p.add_argument("--hf-dataset", type=str, default="nvidia/Nemotron-ClimbMix")
    p.add_argument("--hf-config", type=str, default="")
    p.add_argument("--hf-split", type=str, default="train")
    p.add_argument("--hf-token-field", type=str, default="tokens")
    p.add_argument("--hf-shuffle-buffer", type=int, default=10000)
    p.add_argument("--hf-val-examples", type=int, default=2048)
    return p.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_amp(amp_arg: str, device: torch.device) -> Tuple[bool, Optional[torch.dtype], bool]:
    if device.type != "cuda" or amp_arg == "none":
        return False, None, False
    if amp_arg == "bf16":
        return True, torch.bfloat16, False
    if amp_arg == "fp16":
        return True, torch.float16, True
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


def build_adamw_optimizer(
    model: MindTransformer,
    *,
    lr: float,
    weight_decay: float,
    beta1: float,
    beta2: float,
    eps: float,
    fused_mode: str,
) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay.append(param)
        else:
            no_decay.append(param)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})

    use_fused = False
    if fused_mode == "on":
        use_fused = True
    elif fused_mode == "off":
        use_fused = False
    else:
        use_fused = next(model.parameters()).device.type == "cuda"

    kwargs = dict(lr=float(lr), betas=(float(beta1), float(beta2)), eps=float(eps))
    if use_fused:
        try:
            return torch.optim.AdamW(groups, fused=True, **kwargs)
        except TypeError:
            return torch.optim.AdamW(groups, **kwargs)
    return torch.optim.AdamW(groups, **kwargs)


def read_nanogpt_bin(path: Path) -> np.memmap:
    if not path.exists():
        raise FileNotFoundError(f"missing bin dataset: {path}")
    return np.memmap(path, dtype=np.uint16, mode="r")


def split_train_val(tokens: torch.Tensor, seq_len: int, val_frac: float) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if val_frac <= 0:
        return tokens, None
    need = seq_len + 1
    n = int(tokens.numel() * val_frac)
    if n >= need and tokens.numel() - n >= need:
        return tokens[:-n], tokens[-n:]
    return tokens, None


def sample_batch(tokens: torch.Tensor, batch_size: int, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = tokens.numel() - seq_len - 1
    if max_start < 0:
        raise ValueError("not enough tokens")
    starts = torch.randint(0, max_start + 1, (batch_size,), dtype=torch.long)
    offsets = torch.arange(seq_len + 1, dtype=torch.long)
    window = tokens[starts.unsqueeze(1) + offsets.unsqueeze(0)]
    return window[:, :-1].to(device), window[:, 1:].to(device)


def sample_batch_memmap(tokens: np.memmap, batch_size: int, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = len(tokens) - seq_len - 1
    if max_start < 0:
        raise ValueError("not enough tokens")
    starts = torch.randint(0, max_start + 1, (batch_size,), dtype=torch.long)
    x = torch.empty((batch_size, seq_len), dtype=torch.long)
    y = torch.empty((batch_size, seq_len), dtype=torch.long)
    for i, start in enumerate(starts.tolist()):
        chunk = np.asarray(tokens[start : start + seq_len + 1], dtype=np.int64)
        x[i] = torch.from_numpy(chunk[:-1].copy())
        y[i] = torch.from_numpy(chunk[1:].copy())
    return x.to(device), y.to(device)


class StreamingTokenBatcher:
    def __init__(self, dataset: Any, token_field: str, seq_len: int, batch_size: int):
        self.dataset_iter: Iterator[Any] = iter(dataset)
        self.token_field = str(token_field)
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.buffer: List[int] = []
        self.buffer_start = 0

    def _compact_buffer(self) -> None:
        if self.buffer_start <= 0:
            return
        if self.buffer_start >= len(self.buffer):
            self.buffer = []
            self.buffer_start = 0
            return
        if self.buffer_start > 65536 or self.buffer_start > (len(self.buffer) // 2):
            self.buffer = self.buffer[self.buffer_start :]
            self.buffer_start = 0

    def _available_tokens(self) -> int:
        return len(self.buffer) - self.buffer_start

    def _append_next_example(self) -> None:
        example = next(self.dataset_iter)
        if self.token_field not in example:
            raise KeyError(f"missing token field '{self.token_field}' in streaming example")
        tokens = example[self.token_field]
        if tokens is None:
            return
        self.buffer.extend(int(tok) for tok in tokens)

    def next_batch(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.empty((self.batch_size, self.seq_len), dtype=torch.long)
        y = torch.empty((self.batch_size, self.seq_len), dtype=torch.long)
        need = self.seq_len + 1
        for row in range(self.batch_size):
            while self._available_tokens() < need:
                self._append_next_example()
            start = self.buffer_start
            end = start + need
            chunk = self.buffer[start:end]
            self.buffer_start += self.seq_len
            x[row] = torch.tensor(chunk[:-1], dtype=torch.long)
            y[row] = torch.tensor(chunk[1:], dtype=torch.long)
            self._compact_buffer()
        return x.to(device), y.to(device)


def lr_for_step(base_lr: float, step_idx: int, total_steps: int, schedule: str, warmup_steps: int, min_lr_ratio: float) -> float:
    if schedule == "constant":
        return base_lr
    if warmup_steps > 0 and step_idx <= warmup_steps:
        return base_lr * (step_idx / float(max(1, warmup_steps)))
    progress = float(max(0, step_idx - warmup_steps)) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def explore_weight(step_idx: int, total_steps: int, explore_frac: float) -> float:
    if total_steps <= 1:
        return 0.0
    frac = float(max(0.0, min(1.0, explore_frac)))
    if frac <= 0.0:
        return 0.0
    cutoff = max(1, int(math.floor(float(total_steps) * frac)))
    if step_idx > cutoff:
        return 0.0
    progress = float(max(0, step_idx - 1)) / float(max(1, cutoff - 1))
    return max(0.0, 1.0 - progress)


@torch.no_grad()
def estimate_loss(
    model: MindTransformer,
    *,
    train_tokens: torch.Tensor | np.memmap,
    val_tokens: Optional[torch.Tensor | np.memmap],
    use_memmap: bool,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    num_batches: int,
    use_amp: bool,
    amp_dtype: Optional[torch.dtype],
    eval_train: bool,
) -> Tuple[float, float]:
    model_was_training = model.training
    model.eval()

    def sample(source: torch.Tensor | np.memmap) -> Tuple[torch.Tensor, torch.Tensor]:
        if use_memmap:
            return sample_batch_memmap(source, batch_size, seq_len, device)
        return sample_batch(source, batch_size, seq_len, device)

    def run_eval(source: torch.Tensor | np.memmap) -> float:
        losses = []
        for _ in range(num_batches):
            x, y = sample(source)
            amp_ctx = torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp) if use_amp else nullcontext()
            with amp_ctx:
                logits, _ = model.forward(x, use_kv_cache=False, reset_cache=False, compute_nll=True)
                loss = F.cross_entropy(logits.reshape(-1, model.cfg.vocab_size), y.reshape(-1))
            losses.append(float(loss.detach().cpu().item()))
        return float(sum(losses) / max(1, len(losses)))

    train_loss = run_eval(train_tokens) if eval_train else float("nan")
    val_loss = run_eval(val_tokens) if val_tokens is not None else float("nan")
    if model_was_training:
        model.train()
    return train_loss, val_loss


@torch.no_grad()
def estimate_stream_loss(
    model: MindTransformer,
    *,
    eval_batches: List[Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    use_amp: bool,
    amp_dtype: Optional[torch.dtype],
) -> float:
    if not eval_batches:
        return float("nan")
    model_was_training = model.training
    model.eval()
    losses = []
    for x_cpu, y_cpu in eval_batches:
        x = x_cpu.to(device)
        y = y_cpu.to(device)
        amp_ctx = torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp) if use_amp else nullcontext()
        with amp_ctx:
            logits, _ = model.forward(x, use_kv_cache=False, reset_cache=False, compute_nll=True)
            loss = F.cross_entropy(logits.reshape(-1, model.cfg.vocab_size), y.reshape(-1))
        losses.append(float(loss.detach().cpu().item()))
    if model_was_training:
        model.train()
    return float(sum(losses) / max(1, len(losses)))


def qstar_policy_improvement_loss(model: MindTransformer, x: torch.Tensor, logits: torch.Tensor, topk: int, q_temp: float) -> torch.Tensor:
    vocab = int(logits.size(-1))
    k = int(max(2, min(int(topk), vocab)))
    beta = max(float(q_temp), 1e-6)
    bsz, seq = x.shape
    device = x.device
    with torch.no_grad():
        step_logits = logits[:, -1, :]
        _, top_ids = torch.topk(step_logits, k=k, dim=-1)
        x_rep = x.unsqueeze(1).expand(bsz, k, seq).reshape(bsz * k, seq)
        cand = top_ids.reshape(bsz * k, 1)
        x_plus = torch.cat([x_rep, cand], dim=1)
        _, qdbg = model.forward(x_plus, use_kv_cache=False, reset_cache=False, compute_nll=False)
        q_flat = qdbg["q_value_last_batch"].reshape(bsz, k)
        best_q_idx = torch.argmax(q_flat, dim=-1)
        worst_q_idx = torch.argmin(q_flat, dim=-1)
        batch_idx = torch.arange(bsz, device=device)
        chosen_tokens = top_ids[batch_idx, best_q_idx]
        rejected_tokens = top_ids[batch_idx, worst_q_idx]

    log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
    log_pi_chosen = log_probs[batch_idx, chosen_tokens]
    log_pi_rejected = log_probs[batch_idx, rejected_tokens]
    logits_diff = log_pi_chosen - log_pi_rejected
    return -F.logsigmoid(beta * logits_diff).mean()


def infer_dataset_format(args: argparse.Namespace) -> str:
    if args.dataset_format != "auto":
        return str(args.dataset_format)
    if args.train_bin:
        return "nanogpt-bin"
    if args.text:
        return "bpe"
    if args.hf_dataset:
        return "hf-stream"
    return "bpe"


def infer_tokenizer_mode(args: argparse.Namespace, dataset_format: str) -> str:
    if args.tokenizer_mode != "auto":
        return str(args.tokenizer_mode)
    if dataset_format == "hf-stream":
        return "hf-auto"
    return "bpe"


def resolve_tokenizer(args: argparse.Namespace, dataset_format: str) -> Tuple[Optional[Any], int, str]:
    tokenizer_mode = infer_tokenizer_mode(args, dataset_format)
    if tokenizer_mode == "hf-auto":
        if AutoTokenizer is None:
            raise ImportError("transformers is required for --tokenizer-mode hf-auto")
        tokenizer_kwargs = {"use_fast": True, "token": args.hf_token}
        if args.tokenizer_revision:
            tokenizer_kwargs["revision"] = args.tokenizer_revision
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name, **tokenizer_kwargs)
        vocab_size = int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))
        return tokenizer, vocab_size, f"hf:{args.tokenizer_name} vocab={vocab_size}"
    if dataset_format == "hf-stream":
        raise ValueError("hf-stream requires --tokenizer-mode hf-auto or tokenizer-mode=auto")
    tokenizer_path = Path(args.tokenizer_path)
    if not args.text:
        raise ValueError("--text is required when using the local BPE tokenizer path")
    tokenizer = load_or_train_bpe_tokenizer(
        tokenizer_path=tokenizer_path,
        train_text_path=Path(args.text),
        vocab_size=args.tokenizer_vocab_size,
        min_frequency=args.tokenizer_min_frequency,
        special_tokens_spec=args.tokenizer_special_tokens,
    )
    vocab_size = int(tokenizer.get_vocab_size())
    return tokenizer, vocab_size, f"bpe:{tokenizer_path} vocab={vocab_size}"


def build_hf_dataset(
    *,
    dataset_name: str,
    config_name: str,
    split: str,
    shuffle_buffer: int,
    seed: int,
    hf_token: str,
    take_examples: int = 0,
    skip_examples: int = 0,
) -> Any:
    if load_dataset is None:
        raise ImportError("datasets is required for Hugging Face streaming")
    dataset = load_dataset(
        dataset_name,
        name=(config_name or None),
        split=split,
        streaming=True,
        token=hf_token,
    )
    if shuffle_buffer > 0:
        dataset = dataset.shuffle(buffer_size=int(shuffle_buffer), seed=int(seed))
    if skip_examples > 0:
        dataset = dataset.skip(int(skip_examples))
    if take_examples > 0:
        dataset = dataset.take(int(take_examples))
    return dataset


def materialize_stream_eval_batches(
    *,
    dataset: Any,
    token_field: str,
    seq_len: int,
    batch_size: int,
    num_batches: int,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    batcher = StreamingTokenBatcher(dataset, token_field=token_field, seq_len=seq_len, batch_size=batch_size)
    batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(num_batches):
        x, y = batcher.next_batch(torch.device("cpu"))
        batches.append((x.cpu(), y.cpu()))
    return batches


def main() -> None:
    args = parse_args()
    if args.hf_token:
        os.environ["HF_TOKEN"] = args.hf_token
        os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", args.hf_token)
    if args.gradient_accumulation_steps < 1:
        raise ValueError("gradient-accumulation-steps must be >= 1")
    if args.nanogpt_compare:
        args.qstar_value_weight = 0.0
        args.qstar_policy_weight = 0.0
        args.qstar_policy_prob = 0.0
        args.qvalue_ce_modulation = 0.0
        args.planner_ce_weight = 0.0
        args.planner_gate_loss_weight = 0.0
        args.moe_aux_weight = 0.0
        args.router_z_loss_weight = 0.0
        args.eval_train = True

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dataset_format = infer_dataset_format(args)
    tokenizer_obj, tokenizer_vocab_size, tokenizer_desc = resolve_tokenizer(args, dataset_format)
    device = resolve_device(args.device)
    use_amp, amp_dtype, use_scaler = resolve_amp(args.amp, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    payload = torch.load(args.checkpoint, map_location="cpu") if args.checkpoint else None
    if payload is not None and isinstance(payload.get("cfg"), dict):
        cfg = MindConfig(**payload["cfg"])
    else:
        cfg = MindConfig()
    cfg.vocab_size = int(tokenizer_vocab_size)
    if args.dropout >= 0.0:
        cfg.attn_dropout = float(args.dropout)
        cfg.resid_dropout = float(args.dropout)
    if int(args.moe_top_layers_override) > 0:
        cfg.moe_top_layers = int(args.moe_top_layers_override)
    if args.seq_len > cfg.max_seq_len:
        raise ValueError(f"seq-len {args.seq_len} exceeds configured max_seq_len {cfg.max_seq_len}")

    raw_model = MindTransformer(cfg).to(device)
    optimizer_resume_state = None
    global_step = 0
    vocab_resized_from = None

    if payload is not None:
        checkpoint_vocab = int(payload.get("cfg", {}).get("vocab_size", cfg.vocab_size))
        if checkpoint_vocab != int(cfg.vocab_size):
            raw_model.resize_token_embeddings(checkpoint_vocab)
        missing, unexpected = raw_model.load_state_dict(payload["model_state"], strict=False)
        if checkpoint_vocab != int(cfg.vocab_size):
            vocab_resized_from = raw_model.resize_token_embeddings(cfg.vocab_size)
        if missing or unexpected:
            print(f"checkpoint load strict=False: missing={len(missing)} unexpected={len(unexpected)}")
            if missing:
                print("missing sample:", ", ".join(missing[:6]))
            if unexpected:
                print("unexpected sample:", ", ".join(unexpected[:6]))
        global_step = int(payload.get("global_step", 0))
        optimizer_resume_state = payload.get("optimizer_state")

    if args.ablate_planner and raw_model.planner_gate_bias is not None:
        raw_model.cfg.planner_surprise_scale = 0.0
        with torch.no_grad():
            raw_model.planner_gate_bias.fill_(-20.0)
    if args.ablate_moe:
        raw_model.cfg.moe_delta_scale = 0.0
        args.moe_aux_weight = 0.0
        args.moe_aux_weight_peak = 0.0
        args.moe_router_jitter_peak = 0.0

    optimizer = build_adamw_optimizer(
        raw_model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        beta1=args.adamw_beta1,
        beta2=args.adamw_beta2,
        eps=args.adamw_eps,
        fused_mode=args.adamw_fused,
    )
    if args.resume_optimizer and isinstance(optimizer_resume_state, dict):
        if vocab_resized_from is not None:
            print("skipping optimizer resume because token embeddings were resized for the GPT-2 tokenizer")
        else:
            optimizer.load_state_dict(optimizer_resume_state)

    model: MindTransformer = raw_model
    if args.compile == "on":
        model = torch.compile(raw_model)  # type: ignore[assignment]

    use_memmap = False
    use_streaming = False
    dataset_desc = ""
    data_source = args.text if args.text else args.hf_dataset
    eval_batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
    train_tokens: torch.Tensor | np.memmap
    val_tokens: Optional[torch.Tensor | np.memmap]

    if dataset_format == "nanogpt-bin":
        train_path = Path(args.train_bin) if args.train_bin else Path("train.bin")
        val_path = Path(args.val_bin) if args.val_bin else Path("val.bin")
        train_tokens = read_nanogpt_bin(train_path)
        val_tokens = read_nanogpt_bin(val_path) if val_path.exists() else None
        use_memmap = True
        dataset_desc = f"train_bin={train_path} val_bin={val_path if val_tokens is not None else 'NONE'}"
    elif dataset_format == "hf-stream":
        use_streaming = True
        val_examples = max(0, int(args.hf_val_examples))
        train_dataset = build_hf_dataset(
            dataset_name=args.hf_dataset,
            config_name=args.hf_config,
            split=args.hf_split,
            shuffle_buffer=args.hf_shuffle_buffer,
            seed=args.seed,
            hf_token=args.hf_token,
            skip_examples=val_examples,
        )
        train_batcher = StreamingTokenBatcher(
            train_dataset,
            token_field=args.hf_token_field,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
        )
        if args.eval_every > 0 and args.eval_batches > 0 and val_examples > 0:
            eval_dataset = build_hf_dataset(
                dataset_name=args.hf_dataset,
                config_name=args.hf_config,
                split=args.hf_split,
                shuffle_buffer=args.hf_shuffle_buffer,
                seed=args.seed,
                hf_token=args.hf_token,
                take_examples=val_examples,
            )
            eval_batches = materialize_stream_eval_batches(
                dataset=eval_dataset,
                token_field=args.hf_token_field,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                num_batches=args.eval_batches,
            )
        train_tokens = torch.empty(0, dtype=torch.long)
        val_tokens = None
        dataset_desc = (
            f"hf_dataset={args.hf_dataset}"
            + (f" config={args.hf_config}" if args.hf_config else "")
            + f" split={args.hf_split} token_field={args.hf_token_field} "
            f"val_examples={val_examples} shuffle_buffer={args.hf_shuffle_buffer}"
        )
    else:
        if tokenizer_obj is None:
            raise RuntimeError("tokenizer resolution failed for the local dataset path")
        if not args.text:
            raise ValueError("--text is required when dataset-format is bpe/auto without --train-bin.")
        text_path = Path(args.text)
        tokens_all = encode_file_with_bpe(tokenizer_obj, text_path)
        train_tokens, val_tokens = split_train_val(tokens_all, args.seq_len, args.val_frac)
        dataset_desc = (
            f"dataset={args.text} tokenizer={args.tokenizer_path} vocab={tokenizer_vocab_size} "
            f"train_tokens={train_tokens.numel()} val_tokens={0 if val_tokens is None else val_tokens.numel()}"
        )

    if vocab_resized_from is not None:
        print(f"resized token embeddings from {vocab_resized_from} to {cfg.vocab_size} for {tokenizer_desc}")
    print(
        f"model params={sum(param.numel() for param in raw_model.parameters()):,} "
        f"max_seq_len={cfg.max_seq_len} seq_len={args.seq_len} tokenizer={tokenizer_desc}"
    )
    print(dataset_desc)
    print(
        f"grad_acc={args.gradient_accumulation_steps} compile={args.compile} "
        f"moe_explore_frac={args.moe_explore_frac:.2f} jitter_peak={args.moe_router_jitter_peak:.3f} "
        f"aux_base={args.moe_aux_weight:.4f} aux_peak={args.moe_aux_weight_peak:.4f} "
        f"router_z_w={args.router_z_loss_weight:.4f} moe_top_layers={cfg.moe_top_layers} "
        f"nanogpt_compare={args.nanogpt_compare}"
    )

    monitor_path = Path(args.monitor_csv)
    write_header = (not monitor_path.exists()) or monitor_path.stat().st_size == 0
    csv_file = monitor_path.open("a", newline="", encoding="utf-8")
    fields = [
        "step",
        "train_loss",
        "val_loss",
        "best_val_loss",
        "loss",
        "ce_loss",
        "ce_weighted",
        "planner_ce",
        "planner_gate_loss",
        "planner_gain",
        "qstar_loss",
        "qstar_policy_loss",
        "router_z_loss",
        "router_entropy",
        "router_load_cv",
        "moe_aux",
        "moe_active",
        "qstar_value_last",
        "lr",
        "tok_s",
        "gpu_mem_gb",
    ]
    writer = csv.DictWriter(csv_file, fieldnames=list(dict.fromkeys(fields)))
    if write_header:
        writer.writeheader()
        csv_file.flush()

    best_val = float("inf")
    t0 = time.time()
    total_tokens_processed = 0

    def sample_train() -> Tuple[torch.Tensor, torch.Tensor]:
        if use_streaming:
            return train_batcher.next_batch(device)
        if use_memmap:
            return sample_batch_memmap(train_tokens, args.batch_size, args.seq_len, device)
        return sample_batch(train_tokens, args.batch_size, args.seq_len, device)

    for step_idx in range(1, args.steps + 1):
        cur_lr = lr_for_step(args.lr, step_idx, args.steps, args.lr_schedule, args.warmup_steps, args.min_lr_ratio)
        ew = explore_weight(step_idx, args.steps, args.moe_explore_frac)
        cur_jitter = float(max(0.0, args.moe_router_jitter_peak) * ew)
        cur_moe_aux_weight = float(args.moe_aux_weight + max(0.0, args.moe_aux_weight_peak - args.moe_aux_weight) * ew)
        raw_model.cfg.moe_router_jitter = cur_jitter
        for group in optimizer.param_groups:
            group["lr"] = cur_lr
        optimizer.zero_grad(set_to_none=True)
        agg_loss = 0.0
        agg_ce = 0.0
        agg_ce_weighted = 0.0
        agg_planner_ce = 0.0
        agg_planner_gate_loss = 0.0
        agg_planner_gain = 0.0
        agg_qstar_loss = 0.0
        agg_qpi = 0.0
        agg_router_z = 0.0
        agg_router_ent = 0.0
        agg_router_lcv = 0.0
        agg_moe_aux = 0.0
        agg_moe_active = 0.0
        agg_qv = 0.0

        for _ in range(args.gradient_accumulation_steps):
            x, y = sample_train()
            amp_ctx = torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp) if use_amp else nullcontext()
            with amp_ctx:
                logits, dbg = model.forward(x, use_kv_cache=False, reset_cache=False, compute_nll=True)
                token_ce = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1), reduction="none").view_as(y)
                ce_raw = token_ce.mean()
                ce = ce_raw
                if float(args.qvalue_ce_modulation) > 0.0:
                    q_values_seq = dbg.get("q_values_seq")
                    if isinstance(q_values_seq, torch.Tensor) and q_values_seq.dim() == 2 and q_values_seq.size(0) == y.size(0):
                        weights = torch.ones_like(token_ce)
                        q_len = min(int(q_values_seq.size(1)), int(token_ce.size(1)))
                        if q_len > 0:
                            qsig = torch.sigmoid(q_values_seq[:, :q_len].detach())
                            w_tok = 1.0 + float(args.qvalue_ce_modulation) * (0.5 - qsig)
                            weights[:, :q_len] = w_tok.clamp(0.5, 1.5).to(dtype=weights.dtype)
                        ce = (token_ce * weights).mean()
                planner_ce = dbg.get("planner_ce", torch.tensor(0.0, device=device))
                planner_gain = dbg.get("planner_gain", torch.tensor(0.0, device=device))
                planner_gate = dbg.get("planner_gate", torch.tensor(0.0, device=device))
                gate_target = torch.sigmoid(8.0 * planner_gain.detach()).clamp(0.0, 1.0)
                planner_gate_loss = F.mse_loss(planner_gate, gate_target)
                qloss = dbg["qstar_loss"]
                qpi = torch.tensor(0.0, device=device)
                if args.qstar_policy_weight > 0 and float(torch.rand((), device=device).item()) < float(args.qstar_policy_prob):
                    qpi = qstar_policy_improvement_loss(model, x, logits, args.qstar_policy_topk, args.qstar_policy_temp)
                total = ce
                total = total + float(args.planner_ce_weight) * planner_ce
                total = total + float(args.planner_gate_loss_weight) * planner_gate_loss
                total = total + float(args.qstar_value_weight) * qloss
                total = total + float(args.qstar_policy_weight) * qpi
                total = total + cur_moe_aux_weight * dbg["moe_aux"]
                total = total + float(args.router_z_loss_weight) * dbg.get("router_z_loss", torch.tensor(0.0, device=device))
                total = total / float(args.gradient_accumulation_steps)

            if use_scaler:
                scaler.scale(total).backward()
            else:
                total.backward()

            agg_loss += float(total.detach().cpu().item()) * float(args.gradient_accumulation_steps)
            agg_ce += float(ce_raw.detach().cpu().item())
            agg_ce_weighted += float(ce.detach().cpu().item())
            agg_planner_ce += float(planner_ce.detach().cpu().item())
            agg_planner_gate_loss += float(planner_gate_loss.detach().cpu().item())
            agg_planner_gain += float(planner_gain.detach().cpu().item())
            agg_qstar_loss += float(qloss.detach().cpu().item())
            agg_qpi += float(qpi.detach().cpu().item())
            agg_router_z += float(dbg.get("router_z_loss", torch.tensor(0.0, device=device)).detach().cpu().item())
            agg_router_ent += float(dbg.get("router_entropy", torch.tensor(0.0, device=device)).detach().cpu().item())
            agg_router_lcv += float(dbg.get("router_load_cv", torch.tensor(0.0, device=device)).detach().cpu().item())
            agg_moe_aux += float(dbg["moe_aux"].detach().cpu().item())
            agg_moe_active += float(dbg["moe_active"].detach().cpu().item())
            agg_qv += float(dbg["q_value_last"].detach().cpu().item())

        if use_scaler:
            scaler.unscale_(optimizer)
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            optimizer.step()

        global_step += 1
        loss = agg_loss / float(args.gradient_accumulation_steps)
        ce_v = agg_ce / float(args.gradient_accumulation_steps)
        ce_w_v = agg_ce_weighted / float(args.gradient_accumulation_steps)
        planner_ce_v = agg_planner_ce / float(args.gradient_accumulation_steps)
        planner_gate_loss_v = agg_planner_gate_loss / float(args.gradient_accumulation_steps)
        planner_gain_v = agg_planner_gain / float(args.gradient_accumulation_steps)
        ql_v = agg_qstar_loss / float(args.gradient_accumulation_steps)
        qpi_v = agg_qpi / float(args.gradient_accumulation_steps)
        rz_v = agg_router_z / float(args.gradient_accumulation_steps)
        rent_v = agg_router_ent / float(args.gradient_accumulation_steps)
        rlcv_v = agg_router_lcv / float(args.gradient_accumulation_steps)
        moe_aux_v = agg_moe_aux / float(args.gradient_accumulation_steps)
        moe_active_v = agg_moe_active / float(args.gradient_accumulation_steps)
        qv = agg_qv / float(args.gradient_accumulation_steps)

        total_tokens_processed += args.batch_size * args.seq_len * args.gradient_accumulation_steps

        train_eval = float("nan")
        last_val = float("nan")
        if args.eval_every > 0 and (step_idx % args.eval_every == 0 or step_idx == args.steps):
            if use_streaming:
                last_val = estimate_stream_loss(
                    model,
                    eval_batches=eval_batches,
                    device=device,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                )
            elif val_tokens is not None:
                train_eval, last_val = estimate_loss(
                    model,
                    train_tokens=train_tokens,
                    val_tokens=val_tokens,
                    use_memmap=use_memmap,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    device=device,
                    num_batches=args.eval_batches,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                    eval_train=args.eval_train,
                )
            if math.isfinite(last_val) and last_val < best_val:
                best_val = last_val
                raw_model.save_checkpoint(args.best_out, optimizer.state_dict(), global_step, data_source)
                print(f"new best val_loss={best_val:.4f} at step {global_step}")

        tok_s = total_tokens_processed / max(1e-6, time.time() - t0)
        gpu_mem = float(torch.cuda.memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
        writer.writerow(
            {
                "step": global_step,
                "train_loss": train_eval,
                "val_loss": last_val,
                "best_val_loss": best_val if math.isfinite(best_val) else float("nan"),
                "loss": loss,
                "ce_loss": ce_v,
                "ce_weighted": ce_w_v,
                "planner_ce": planner_ce_v,
                "planner_gate_loss": planner_gate_loss_v,
                "planner_gain": planner_gain_v,
                "qstar_loss": ql_v,
                "qstar_policy_loss": qpi_v,
                "router_z_loss": rz_v,
                "router_entropy": rent_v,
                "router_load_cv": rlcv_v,
                "moe_aux": moe_aux_v,
                "moe_active": moe_active_v,
                "qstar_value_last": qv,
                "lr": cur_lr,
                "tok_s": tok_s,
                "gpu_mem_gb": gpu_mem,
            }
        )
        if step_idx % args.log_every == 0 or step_idx == 1:
            print(
                f"step={global_step} loss={loss:.4f} ce={ce_v:.4f} ce_w={ce_w_v:.4f} "
                f"plan_ce={planner_ce_v:.4f} plan_gate_l={planner_gate_loss_v:.4f} plan_gain={planner_gain_v:.4f} "
                f"qloss={ql_v:.4f} qpi={qpi_v:.4f} rzl={rz_v:.4f} rent={rent_v:.3f} rlcv={rlcv_v:.3f} moe_aux={moe_aux_v:.4f} "
                f"moe_active={moe_active_v:.2f} qv={qv:.3f} lr={cur_lr:.2e} "
                + (f"train={train_eval:.4f} " if math.isfinite(train_eval) else "")
                + (f"val={last_val:.4f} best={best_val:.4f}" if math.isfinite(last_val) else "")
            )
            csv_file.flush()
        if args.save_every > 0 and step_idx % args.save_every == 0:
            raw_model.save_checkpoint(args.out, optimizer.state_dict(), global_step, data_source)
        if args.stop_loss > 0 and loss <= args.stop_loss:
            print(f"stop-loss reached: loss={loss:.4f} <= {args.stop_loss:.4f}")
            break
        if args.status_json:
            Path(args.status_json).write_text(
                json.dumps(
                    {
                        "step": global_step,
                        "loss": loss,
                        "ce_loss": ce_v,
                        "ce_weighted": ce_w_v,
                        "planner_ce": planner_ce_v,
                        "planner_gate_loss": planner_gate_loss_v,
                        "planner_gain": planner_gain_v,
                        "qstar_loss": ql_v,
                        "qstar_policy_loss": qpi_v,
                        "router_z_loss": rz_v,
                        "router_entropy": rent_v,
                        "router_load_cv": rlcv_v,
                        "moe_aux": moe_aux_v,
                        "moe_active": moe_active_v,
                        "qstar_value_last": qv,
                        "train_loss": train_eval if math.isfinite(train_eval) else None,
                        "val_loss": last_val if math.isfinite(last_val) else None,
                        "best_val_loss": best_val if math.isfinite(best_val) else None,
                        "lr": cur_lr,
                        "tok_s": tok_s,
                        "gpu_mem_gb": gpu_mem,
                        "timestamp": time.time(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    raw_model.save_checkpoint(args.out, optimizer.state_dict(), global_step, data_source)
    csv_file.close()
    print(f"saved: {args.out}")
    print(f"best: {args.best_out}")
    print(f"metrics: {args.monitor_csv}")


if __name__ == "__main__":
    main()

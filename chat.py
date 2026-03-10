from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, List

import torch
import torch.nn.functional as F

from bpe_tokenizer import decode_ids_with_bpe, encode_text_with_bpe, load_bpe_tokenizer
from model import MindConfig, MindTransformer

try:
    from transformers import AutoTokenizer
except ImportError:  # pragma: no cover
    AutoTokenizer = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Stable chat. Defaults to the GPT-2 tokenizer and the latest stable_v24h "
            "checkpoint so it can run via `python chat.py`."
        )
    )
    p.add_argument("--checkpoint", type=str, default="checkpoint_117m_step10k.pt")
    p.add_argument("--checkpoint-dir", type=str, default="")
    p.add_argument("--tokenizer-mode", type=str, default="hf-auto", choices=["bpe", "hf-auto"])
    p.add_argument("--tokenizer-path", type=str, default="bpe_32k.json")
    p.add_argument("--tokenizer-name", type=str, default="gpt2")
    p.add_argument(
        "--hf-token",
        type=str,
        default=os.environ.get("HF_TOKEN", os.environ.get("HUGGINGFACE_HUB_TOKEN", "")),
        help="Optional Hugging Face token. Defaults to HF_TOKEN/HUGGINGFACE_HUB_TOKEN from the environment.",
    )
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repeat-penalty", type=float, default=1.12)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--qstar-alpha", type=float, default=0.0)
    p.add_argument("--qstar-candidates", type=int, default=0)
    p.add_argument("--auto-reload", action="store_true")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument(
        "--use-kv-cache",
        action="store_true",
        help="Use KV-cache decoding for speed. Default is cache-off to match training behavior more closely.",
    )
    return p.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def apply_sampling(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    out = logits
    if top_k > 0 and top_k < out.shape[-1]:
        vals, idx = torch.topk(out, k=top_k, dim=-1)
        masked = torch.full_like(out, float("-inf"))
        masked.scatter_(1, idx, vals)
        out = masked
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(out, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        out = torch.full_like(out, float("-inf"))
        out.scatter_(1, sorted_idx, sorted_logits)
    return out


def repeat_penalty(logits: torch.Tensor, ids: List[int], penalty: float) -> torch.Tensor:
    if penalty <= 1.0 or not ids:
        return logits
    out = logits.clone()
    for token_id in set(ids):
        if 0 <= token_id < out.shape[-1]:
            value = out[:, token_id]
            out[:, token_id] = torch.where(value > 0, value / penalty, value * penalty)
    return out


def list_checkpoints(checkpoint_dir: Path) -> List[Path]:
    if not checkpoint_dir.exists() or not checkpoint_dir.is_dir():
        return []
    return sorted(
        [path for path in checkpoint_dir.glob("*.pt") if path.is_file()],
        key=lambda path: path.stat().st_mtime,
    )


def resolve_checkpoint_path(checkpoint_arg: str) -> Path:
    checkpoint_path = Path(checkpoint_arg)
    if checkpoint_path.exists():
        return checkpoint_path
    candidates = list_checkpoints(Path.cwd())
    if not candidates:
        raise FileNotFoundError(f"missing checkpoint: {checkpoint_path}")
    return candidates[-1]


def load_tokenizer(args: argparse.Namespace) -> tuple[Any, int, str]:
    if args.tokenizer_mode == "hf-auto":
        if AutoTokenizer is None:
            raise ImportError("transformers is required for --tokenizer-mode hf-auto")
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name, use_fast=True, token=args.hf_token)
        vocab_size = int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))
        return tokenizer, vocab_size, f"hf:{args.tokenizer_name}"
    tokenizer = load_bpe_tokenizer(Path(args.tokenizer_path))
    vocab_size = int(tokenizer.get_vocab_size())
    return tokenizer, vocab_size, f"bpe:{args.tokenizer_path}"


def encode_prompt(tokenizer: Any, tokenizer_mode: str, text: str) -> List[int]:
    if tokenizer_mode == "hf-auto":
        ids = tokenizer.encode(text, add_special_tokens=False)
        return [int(tok) for tok in ids] if ids else [0]
    return encode_text_with_bpe(tokenizer, text)


def decode_tokens(tokenizer: Any, tokenizer_mode: str, ids: List[int]) -> str:
    if tokenizer_mode == "hf-auto":
        return tokenizer.decode(ids, skip_special_tokens=False)
    return decode_ids_with_bpe(tokenizer, ids)


def load_model_from_checkpoint(
    *,
    checkpoint_path: Path,
    device: torch.device,
    tokenizer_vocab_size: int,
) -> tuple[MindTransformer, MindConfig]:
    payload = torch.load(checkpoint_path, map_location="cpu")
    cfg = MindConfig(**payload["cfg"])
    if int(tokenizer_vocab_size) != int(cfg.vocab_size):
        raise ValueError(
            f"tokenizer vocab mismatch: tokenizer={tokenizer_vocab_size} cfg.vocab_size={cfg.vocab_size}"
        )
    model = MindTransformer(cfg).to(device)
    model.load_state_dict(payload["model_state"], strict=True)
    model.eval()
    return model, cfg


@torch.no_grad()
def sample_next(
    model: MindTransformer,
    out: torch.Tensor,
    recent: List[int],
    temperature: float,
    top_k: int,
    top_p: float,
    rep_penalty: float,
    qstar_alpha: float,
    qstar_candidates: int,
    use_kv_cache: bool,
) -> int:
    if use_kv_cache:
        logits, _ = model.forward(out[:, -1:], use_kv_cache=True, reset_cache=False, compute_nll=False)
    else:
        logits, _ = model.forward(out, use_kv_cache=False, reset_cache=False, compute_nll=False)

    step = logits[:, -1, :] / max(1e-6, float(temperature))
    step = repeat_penalty(step, recent, rep_penalty)
    step = apply_sampling(step, top_k, top_p)
    probs = F.softmax(step, dim=-1)

    if qstar_alpha > 0.0 and qstar_candidates > 1:
        k = min(int(qstar_candidates), probs.shape[-1])
        candidate_probs, candidate_ids = torch.topk(probs, k=k, dim=-1)
        candidate_probs = candidate_probs / candidate_probs.sum(dim=-1, keepdim=True)
        batch = out.shape[0]
        seq = out.shape[1]
        x_rep = out.unsqueeze(1).expand(batch, k, seq).reshape(batch * k, seq)
        cand = candidate_ids.reshape(batch * k, 1)
        x_plus = torch.cat([x_rep, cand], dim=1)
        _, qdbg = model.forward(x_plus, use_kv_cache=False, reset_cache=False, compute_nll=False)
        q_values = qdbg["q_value_last_batch"].reshape(batch, k)
        mix = torch.log(candidate_probs + 1e-8) + float(qstar_alpha) * q_values
        best_idx = torch.argmax(mix, dim=-1)
        return int(candidate_ids[0, int(best_idx.item())].item())

    return int(torch.multinomial(probs, num_samples=1).item())


def main() -> None:
    args = parse_args()
    if args.hf_token:
        os.environ["HF_TOKEN"] = args.hf_token
        os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", args.hf_token)

    device = resolve_device(args.device)
    tokenizer, tokenizer_vocab_size, tokenizer_desc = load_tokenizer(args)
    checkpoint_path = resolve_checkpoint_path(args.checkpoint)
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else checkpoint_path.parent
    model, cfg = load_model_from_checkpoint(
        checkpoint_path=checkpoint_path,
        device=device,
        tokenizer_vocab_size=tokenizer_vocab_size,
    )
    checkpoint_mtime = checkpoint_path.stat().st_mtime

    print(
        f"loaded: {checkpoint_path}\n"
        f"tokenizer: {tokenizer_desc}\n"
        f"device: {device.type} | vocab_size: {cfg.vocab_size} | max_seq_len: {cfg.max_seq_len} | cache_max_len: {cfg.cache_max_len}\n"
        f"sampling: temp={args.temperature} top_k={args.top_k} top_p={args.top_p} repeat_penalty={args.repeat_penalty} "
        f"qstar_alpha={args.qstar_alpha} qstar_candidates={args.qstar_candidates} use_kv_cache={args.use_kv_cache}\n"
        "commands: /reset, /reload, /ckpt, /use <index|name>, /exit"
    )

    while True:
        if args.auto_reload and checkpoint_path.exists():
            new_mtime = checkpoint_path.stat().st_mtime
            if new_mtime > checkpoint_mtime:
                model, cfg = load_model_from_checkpoint(
                    checkpoint_path=checkpoint_path,
                    device=device,
                    tokenizer_vocab_size=tokenizer_vocab_size,
                )
                checkpoint_mtime = new_mtime
                print(f"[auto-reload] loaded updated checkpoint: {checkpoint_path}")

        user = input("\nYou: ")
        if user.strip() == "/exit":
            print("exiting.")
            return
        if user.strip() == "/reset":
            model.reset_kv_cache()
            print("cache reset.")
            continue
        if user.strip() == "/reload":
            model, cfg = load_model_from_checkpoint(
                checkpoint_path=checkpoint_path,
                device=device,
                tokenizer_vocab_size=tokenizer_vocab_size,
            )
            checkpoint_mtime = checkpoint_path.stat().st_mtime
            print(f"reloaded: {checkpoint_path}")
            continue
        if user.strip() == "/ckpt":
            checkpoints = list_checkpoints(checkpoint_dir)
            if not checkpoints:
                print(f"no checkpoints found in: {checkpoint_dir}")
                continue
            print(f"checkpoints in {checkpoint_dir}:")
            for idx, checkpoint in enumerate(checkpoints, start=1):
                marker = " <- current" if checkpoint.resolve() == checkpoint_path.resolve() else ""
                print(f"{idx}. {checkpoint.name}{marker}")
            continue
        if user.strip().startswith("/use "):
            target = user.strip()[5:].strip()
            checkpoints = list_checkpoints(checkpoint_dir)
            chosen: Path | None = None
            if target.isdigit():
                index = int(target)
                if 1 <= index <= len(checkpoints):
                    chosen = checkpoints[index - 1]
            else:
                candidate = checkpoint_dir / target
                if candidate.exists() and candidate.is_file():
                    chosen = candidate
            if chosen is None:
                print("invalid checkpoint selection. use /ckpt to list available checkpoints.")
                continue
            checkpoint_path = chosen
            model, cfg = load_model_from_checkpoint(
                checkpoint_path=checkpoint_path,
                device=device,
                tokenizer_vocab_size=tokenizer_vocab_size,
            )
            checkpoint_mtime = checkpoint_path.stat().st_mtime
            print(f"switched to checkpoint: {checkpoint_path}")
            continue

        prompt_ids = encode_prompt(tokenizer, args.tokenizer_mode, user)
        x = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)

        model.reset_kv_cache()
        if args.use_kv_cache:
            model.forward(x, use_kv_cache=True, reset_cache=True, compute_nll=False)
        out = x
        generated: List[int] = []
        recent = prompt_ids[-256:]

        for _ in range(args.max_new_tokens):
            next_id = sample_next(
                model=model,
                out=out,
                recent=recent,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                rep_penalty=args.repeat_penalty,
                qstar_alpha=args.qstar_alpha,
                qstar_candidates=args.qstar_candidates,
                use_kv_cache=args.use_kv_cache,
            )
            next_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)
            out = torch.cat([out, next_tensor], dim=1)
            generated.append(next_id)
            recent.append(next_id)
            if len(recent) > 256:
                recent = recent[-256:]
            if out.shape[1] >= cfg.max_seq_len:
                break

        print("Model:", decode_tokens(tokenizer, args.tokenizer_mode, generated))


if __name__ == "__main__":
    main()

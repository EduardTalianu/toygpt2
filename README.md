# stable_v25

`stable_v25` is a cleaned, public-facing copy of the `stable_v24h` workspace.

It contains:

- A custom autoregressive language model implementation in PyTorch
- Training and inference scripts
- A browser-based training monitor
- Existing checkpoint and metrics artifacts from the local workspace

This copy was adapted for publication by removing hardcoded personal secrets and replacing machine-specific example paths with generic ones.

## What This Project Is

The core model is `MindTransformer`, defined in [model.py](./model.py). It is not a plain GPT-2 clone. It uses a GPT-like language-modeling backbone, but adds several experimental mechanisms:

- Alternating transformer-style and Mamba-style blocks
- Rotary position encoding in attention
- Fine-grained MoE routing in upper layers
- A planner head mixed into the base logits
- A pointer-style copy mechanism
- A Q-value head used for auxiliary training and optional decoding-time reranking
- A small test-time training style adapter inside Mamba blocks

The default model family in code is roughly GPT-2-small scale in depth, but the actual checkpointed model in this workspace is larger than standard `nanoGPT` GPT-2-small because of the extra components.

## Repository Layout

- [model.py](./model.py): model definition and configuration
- [train.py](./train.py): training entry point
- [chat.py](./chat.py): interactive chat/inference script with GPT-2 tokenizer support
- [chat_updated.py](./chat_updated.py): alternate BPE-only chat script
- [bpe_tokenizer.py](./bpe_tokenizer.py): local byte-level BPE utilities
- [monitor_training.py](./monitor_training.py): local HTTP dashboard for training metrics
- [commands.txt](./commands.txt): example commands with generic data paths
- `checkpoint_117m_step10k*.pt`: saved checkpoints
- `checkpoint_117m_step10k_metrics.csv`: training metrics log
- `checkpoint_117m_step10k_status.json`: latest status snapshot

## Model Configuration

The default `MindConfig` in [model.py](./model.py) is:

- `vocab_size=32000`
- `d_model=744`
- `n_layers=12`
- `n_heads=12`
- `d_ff=2976`
- `max_seq_len=256`

The included best checkpoint stores its own config and uses a GPT-2-sized vocabulary (`50257`) together with enabled planner, pointer, MoE, and TTT features.

## Tokenizers

This project supports two tokenizer paths:

1. Hugging Face tokenizer mode
2. Local byte-level BPE mode

### Hugging Face mode

`train.py` and `chat.py` default to:

- `--tokenizer-mode hf-auto`
- `--tokenizer-name gpt2`

That means the normal default path uses the GPT-2 tokenizer family through `transformers.AutoTokenizer`.

### Local BPE mode

[bpe_tokenizer.py](./bpe_tokenizer.py) can train or load a byte-level BPE tokenizer using the `tokenizers` library. This path is useful for standalone local corpora or custom vocab sizes.

## Requirements

At minimum, the code expects:

- Python 3.10+
- `torch`
- `numpy`

Optional packages depending on workflow:

- `transformers` for GPT-2 tokenizer loading
- `datasets` for Hugging Face streaming datasets
- `tokenizers` for local BPE training/loading

Example install:

```bash
pip install torch numpy transformers datasets tokenizers
```

## Training

The main training entry point is [train.py](./train.py).

Example with `nanogpt`-style binary token files:

```bash
python train.py \
  --dataset-format nanogpt-bin \
  --train-bin data/train.bin \
  --val-bin data/val.bin \
  --steps 100000 \
  --batch-size 8 \
  --seq-len 256 \
  --gradient-accumulation-steps 4 \
  --lr 3e-4 \
  --eval-every 100 \
  --eval-batches 10 \
  --out checkpoint_117m_step10k.pt \
  --best-out checkpoint_117m_step10k_best.pt
```

Example with the default GPT-2 tokenizer path:

```bash
python train.py --dataset-format hf-stream --tokenizer-mode hf-auto --tokenizer-name gpt2
```

If a Hugging Face token is required for your dataset or tokenizer access, set it through environment variables instead of editing the source:

```bash
set HF_TOKEN=your_token_here
```

or on Unix-like shells:

```bash
export HF_TOKEN=your_token_here
```

## Chat / Inference

Use [chat.py](./chat.py) for interactive generation:

```bash
python chat.py --checkpoint checkpoint_117m_step10k_best.pt --device auto
```

Useful options:

- `--temperature`
- `--top-k`
- `--top-p`
- `--repeat-penalty`
- `--max-new-tokens`
- `--qstar-alpha`
- `--qstar-candidates`
- `--use-kv-cache`

Interactive commands inside the chat loop:

- `/reset`
- `/reload`
- `/ckpt`
- `/use <index|name>`
- `/exit`

## Training Monitor

Use [monitor_training.py](./monitor_training.py) to inspect CSV and JSON training logs in a local browser dashboard:

```bash
python monitor_training.py --open-browser
```

This serves a local web page with:

- Current loss and speed stats
- Learning-rate and training-progress summaries
- Historical charts derived from the metrics CSV

## Public Release Notes

This `stable_v25` copy was sanitized for publication:

- Removed hardcoded Hugging Face access tokens from source defaults
- Replaced local machine paths in example commands
- Removed generated `__pycache__` artifacts

Still worth reviewing before publishing to a public repository:

- Whether large checkpoint files should remain in Git history
- Whether training metrics or status files reveal anything you do not want to share
- Whether you want a `requirements.txt`, `.gitignore`, or model card

## Notes

- The codebase currently includes experimental ideas in one repository rather than a minimal baseline implementation.
- `chat.py` is the most practical entry point for running the included checkpoint.
- `commands.txt` contains examples, not guaranteed production-ready scripts.

## License

No license file is currently included in this folder. Add one before publishing if you want others to use, modify, or redistribute the project under explicit terms.

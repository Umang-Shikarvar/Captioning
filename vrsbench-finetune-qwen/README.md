# Finetune QWEN-VL-3 on vrsbench

This folder contains a minimal template to finetune a QWEN-VL-3 style model on a dataset used by `vrsbench`.

Files:
- `train.py`: minimal, configurable training script using `accelerate` for mixed precision and single-node distributed training.
- `requirements.txt`: Python dependencies for a typical finetune on an A100.

Quick start (single A100):

1. Create a Python environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Convert VRSBench annotations into a caption-only JSONL (one image + caption per line):

```bash
python prepare_caption_jsonl.py \
  --annotations_dir VRSBench/Annotations_train/Annotations_train \
  --images_dir VRSBench/Images_train/Images_train \
  --output data/vrsbench_caption_train.jsonl
```

Every line in the resulting file has the minimal format `{ "image": "/abs/path/to.png", "text": "Ground-truth caption" }`, which is exactly what `train.py` expects.

3. Run finetuning for 5 epochs on a single A100 (example):

```bash
# Using torchrun (single GPU)
torchrun --nproc_per_node=1 train.py \
  --model_name_or_path /path/to/qwen-vl-3 \
  --train_file data/vrsbench_caption_train.jsonl \
  --output_dir ./outputs/qwenvl3-finetune \
  --epochs 5 \
  --per_device_train_batch_size 8 \
  --gradient_accumulation_steps 2 \
  --lr 2e-5 \
  --processor_name_or_path /path/to/qwen-vl-3-processor \
  --prompt_text "Caption this image." \
  --fp16
```

Notes & tips:
- Replace `/path/to/qwen-vl-3` with your model identifier or local checkpoint path.
- If your processor lives under a different repo name than the model weights, pass it via `--processor_name_or_path`. Otherwise it defaults to `--model_name_or_path`.
- Tune `per_device_train_batch_size` and `gradient_accumulation_steps` to fit GPU memory on A100 (e.g., 40GB).
- Use `accelerate` with `deepspeed` for very large models or multi-node setups.
- By default the dataloader feeds the fixed instruction `"Caption this image."` to the decoder, so the model learns to respond to that generic prompt without requiring user-written instructions. Pass `--prompt_text ""` if you prefer prompt-free captioning.

If you want, I can adapt the script to the exact `vrsbench` dataset format or integrate it into the repo.

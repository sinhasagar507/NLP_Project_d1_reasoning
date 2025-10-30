# SFT/sft_train.py
import os
import argparse
import json
from pathlib import Path
import glob

import torch
import random
import numpy as np

from transformers import AutoTokenizer, AutoModel, TrainingArguments
from transformers import BitsAndBytesConfig
from transformers.trainer_utils import get_last_checkpoint
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType
from peft import prepare_model_for_kbit_training

from tqdm.auto import tqdm

# keep the repo’s trainer/collator unchanged
from sft_trainer import dLLMTrainer, dLLMDataCollator, dLLMSFTDataset, preprocess_dataset


# ------------------------ utils ------------------------
def init_seed(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def resolve_wandb_checkpoint(spec: str, download_root: str) -> str:
    """
    Download a W&B *model* artifact and return a HF checkpoint folder path.
    Accepts 'entity/project/artifact:alias'. If alias missing, uses ':latest'.
    """
    try:
        import wandb
        from wandb import Api
    except Exception as e:
        raise RuntimeError(f"W&B not available to fetch artifact: {e}")

    if ":" not in spec:
        spec = spec + ":latest"

    api = Api()
    art = api.artifact(spec)
    local_root = art.download(root=download_root)

    # Prefer a 'checkpoint-*' inside the artifact, else the root itself.
    cands = sorted(
        glob.glob(os.path.join(local_root, "checkpoint-*")),
        key=lambda p: int(p.rsplit("-", 1)[-1]) if "-" in p else -1,
    )
    return cands[-1] if cands else local_root
# -------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser()

    # Original-ish args
    p.add_argument("--model_name", type=str, default="GSAI-ML/LLaDA-8B-Instruct")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--max_length", type=int, default=4096)
    p.add_argument("--num_epochs", type=int, default=20)
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--grad_accum_steps", type=int, default=4)
    p.add_argument("--output_dir", type=str, default="./checkpoints")
    p.add_argument("--job_name", type=str, default="llada-s1")
    p.add_argument("--train_data", type=str, default="simplescaling/s1K")
    p.add_argument("--debugging", action="store_true")
    p.add_argument("--seed", type=int, default=42)

    # JSONL mode
    p.add_argument("--train_jsonl", type=str, default=None,
                   help="Path to train.jsonl with fields {prompt, completion}")
    p.add_argument("--val_jsonl", type=str, default=None,
                   help="Path to val.jsonl with fields {prompt, completion}")

    # Resume options
    p.add_argument("--resume_from", type=str, default=None,
                   help="Local checkpoint dir (e.g., .../checkpoint-200)")
    p.add_argument("--resume_from_wandb", type=str, default=None,
                   help="W&B artifact like 'entity/project/<artifact>:<alias>'")
    p.add_argument("--resume_download_root", type=str, default="./wandb_ckpts",
                   help="Where to download W&B artifacts")

    # Optimizer choice (defaults to bnb 8-bit AdamW)
    p.add_argument("--optim", type=str, default="paged_adamw_8bit",
                   choices=["adamw_torch", "paged_adamw_8bit"])

    return p.parse_args()


def load_model_and_tokenizer(args):
    tok = AutoTokenizer.from_pretrained(
        args.model_name, padding_side="right", trust_remote_code=True, use_fast=True
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # QLoRA (4-bit)
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModel.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        quantization_config=quant,
        low_cpu_mem_usage=True,
    )

    # LLaDA does not support gradient checkpointing via PEFT helper
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)

    lora_config = LoraConfig(
        r=128,
        lora_alpha=256,
        target_modules=["q_proj", "k_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model = model.to(torch.bfloat16)
    model.config.use_cache = False
    return tok, model


# ---------- JSONL helpers (with tqdm) ----------
def _tokenize_pair(tokenizer, prompt: str, completion: str, max_length: int):
    full = prompt + completion
    ids_full = tokenizer(
        full, return_tensors="pt", truncation=True, max_length=max_length, padding="max_length"
    ).input_ids.squeeze(0)  # [L]
    prompt_enc = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=max_length, padding=False
    )
    prompt_len = prompt_enc.attention_mask.sum(-1)  # shape (1,)
    return ids_full, prompt_len


def _load_jsonl_dataset(jsonl_path: str, tokenizer, max_length: int):
    path = Path(jsonl_path)
    assert path.exists(), f"Missing: {path}"
    with path.open("r", encoding="utf-8") as f:
        total = sum(1 for _ in f)
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in tqdm(f, total=total, desc=f"Tokenizing {path.name}"):
            ex = json.loads(line)
            ids, p_len = _tokenize_pair(tokenizer, ex["prompt"], ex["completion"], max_length)
            rows.append({"input_ids": ids, "prompt_lengths": p_len})
    return rows
# ------------------------------------------------


def load_data(args, tokenizer):
    if args.train_jsonl and args.val_jsonl:
        print(f"[info] JSONL mode: {args.train_jsonl} / {args.val_jsonl}")
        train_rows = _load_jsonl_dataset(args.train_jsonl, tokenizer, args.max_length)
        val_rows = _load_jsonl_dataset(args.val_jsonl, tokenizer, args.max_length)
        train_dataset = dLLMSFTDataset(train_rows, tokenizer, args.max_length)
        eval_dataset = dLLMSFTDataset(val_rows, tokenizer, args.max_length, eval=True)
    else:
        data = load_dataset(args.train_data, split="train")
        train_data, eval_data = preprocess_dataset(data, tokenizer, args.max_length)
        train_dataset = dLLMSFTDataset(train_data, tokenizer, args.max_length)
        eval_dataset = dLLMSFTDataset(eval_data, tokenizer, args.max_length, eval=True)

    print("Train data length:", len(train_dataset))
    print("Eval data length:", len(eval_dataset))
    return train_dataset, eval_dataset


def train_model(args, tokenizer, model):
    train_dataset, eval_dataset = load_data(args, tokenizer)

    out_dir = os.path.join(args.output_dir, args.job_name)
    os.makedirs(out_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        evaluation_strategy="steps",
        logging_steps=2,
        save_total_limit=20,
        learning_rate=args.learning_rate,
        load_best_model_at_end=True,
        weight_decay=0.1,
        max_grad_norm=1.0,
        bf16=True,
        report_to="wandb" if not args.debugging else "none",
        remove_unused_columns=False,    # keep t, prompt_lengths
        optim=args.optim,
        per_device_eval_batch_size=1,
        eval_accumulation_steps=1,
        eval_steps=250,
        save_steps=250,
        seed=args.seed,
        run_name=f"{args.job_name}",
    )

    # ---- resolve resume checkpoint (W&B → explicit local → auto) ----
    resume_ckpt = None
    if args.resume_from_wandb:
        print(f"[resume] W&B artifact: {args.resume_from_wandb}")
        try:
            resume_ckpt = resolve_wandb_checkpoint(args.resume_from_wandb, args.resume_download_root)
            print(f"[resume] Using W&B checkpoint: {resume_ckpt}")
        except Exception as e:
            print(f"[warn] W&B resume failed: {e}")

    if resume_ckpt is None and args.resume_from:
        if os.path.isdir(args.resume_from):
            resume_ckpt = args.resume_from
            print(f"[resume] Using local checkpoint: {resume_ckpt}")
        else:
            print(f"[warn] --resume_from path not found: {args.resume_from}")

    if resume_ckpt is None and os.path.isdir(out_dir):
        auto = get_last_checkpoint(out_dir)
        if auto is None:
            ckpts = [d for d in os.listdir(out_dir) if d.startswith("checkpoint-")]
            if ckpts:
                ckpts.sort(key=lambda x: int(x.split("-")[-1]))
                auto = os.path.join(out_dir, ckpts[-1])
        if auto:
            resume_ckpt = auto
            print(f"[resume] Auto-detected local checkpoint: {resume_ckpt}")

    trainer = dLLMTrainer(
        model=model,
        args=training_args,
        data_collator=dLLMDataCollator(
            tokenizer=tokenizer,
            mask_token_id=126336,          # keep repo behavior
            max_length=args.max_length,
        ),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    trainer.train(resume_from_checkpoint=resume_ckpt)


def main():
    args = parse_args()
    init_seed(args.seed)
    tok, model = load_model_and_tokenizer(args)
    print("[defaults] matched repo for: model_name, batch_size, max_length, num_epochs, "
          "learning_rate, grad_accum_steps, job_name, train_data; "
          "output_dir differs (./checkpoints vs /data0/devaansh).")
    train_model(args, tok, model)


if __name__ == "__main__":
    main()

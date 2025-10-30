#!/usr/bin/env python
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler, Subset
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel

# repo-local helpers (same API as your original)
from generate import generate

# ------------------------- Utilities -------------------------

def init_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def ddp_is_available():
    return "LOCAL_RANK" in os.environ


def setup_ddp_if_needed():
    if ddp_is_available():
        dist.init_process_group("nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return local_rank
    else:
        return 0


def cleanup_ddp_if_needed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def get_rank():
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def get_world_size():
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return 1


class CustomDistributedSampler(DistributedSampler):
    """
    Same as torch's DistributedSampler but ensures total_size is exactly len(dataset)
    (no padding indices added). We still respect rank partitioning.
    """

    def __init__(
        self,
        dataset,
        num_replicas=None,
        rank=None,
        shuffle=True,
        seed=0,
        drop_last=False,
    ):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        if rank >= num_replicas or rank < 0:
            raise ValueError(f"Invalid rank {rank}, rank should be in [0, {num_replicas - 1}]")

        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.drop_last = drop_last

        # exact partition, no padding
        self.total_size = len(self.dataset)
        self.num_samples = len(self.dataset) // self.num_replicas + int(rank < (self.total_size % self.num_replicas))
        self.shuffle = shuffle
        self.seed = seed


# ------------------------- Dataset registry -------------------------

def get_dataset(dataset_name, tokenizer, few_shot, add_reasoning, subsample, train_jsonl=None):
    """
    Returns (dataset, collate_fn). Tries known dataset wrappers from the repo.
    NOTE: AIME removed per request.

    Added `train_jsonl` param to forward SFT train file path for decontamination when needed.
    """
    # Known original datasets
    if dataset_name == "gsm8k":
        from gsm8k import GSM8KDataset
        ds = GSM8KDataset(tokenizer, subsample=subsample, num_examples=few_shot, add_reasoning=add_reasoning)
        return ds, ds.collate_fn
    if dataset_name == "math":
        from math500 import MATH500Dataset
        ds = MATH500Dataset(tokenizer, subsample=subsample, num_examples=few_shot, add_reasoning=add_reasoning)
        return ds, ds.collate_fn
    if dataset_name == "countdown":
        from countdown import CTDDataset
        ds = CTDDataset(tokenizer, subsample=subsample, num_examples=few_shot, add_reasoning=add_reasoning)
        return ds, ds.collate_fn
    if dataset_name == "sudoku":
        from sudoku import SudokuDataset
        ds = SudokuDataset(tokenizer, subsample=subsample, num_examples=few_shot, add_reasoning=add_reasoning)
        return ds, ds.collate_fn

    # Datasets used in SFT (AIME removed)
    if dataset_name == "logiqa":
        from logiqa import LogiQADataset
        ds = LogiQADataset(tokenizer, subsample=subsample, num_examples=few_shot, add_reasoning=add_reasoning)
        return ds, ds.collate_fn
    if dataset_name in ("gpqa", "gpqa_ext"):
        # prefer gpqa_diamond if available (module/file should expose GPQADiamondDataset)
        try:
            # ensure your class file is importable as gpqa_diamond (or change the module name here)
            from gpqa_diamond import GPQADiamondDataset as GPQAClass
        except Exception:
            try:
                from gpqa import GPQADataset as GPQAClass
            except Exception:
                raise
        # GPQADiamondDataset signature: (tokenizer, num_examples=0, add_reasoning=True, train_jsonl=None, subsample=-1, seed=23)
        ds = GPQAClass(tokenizer, num_examples=few_shot, add_reasoning=add_reasoning, train_jsonl=train_jsonl, subsample=subsample)
        return ds, ds.collate_fn

    raise ValueError(
        f"Unknown dataset '{dataset_name}'. "
        "Add a dataset wrapper or change --dataset to one that exists in this repo."
    )
# ------------------------- Evaluation core -------------------------

@torch.no_grad()
def evaluate(
    model,
    tokenizer,
    dataloader,
    gen_length=128,
    temperature=0.0,
    cfg_scale=0.0,
    steps=64,
    block_length=32,
    resume_prefix=0,          # how many examples already processed (for single-GPU resume)
    state_path=None,          # path to write progress as {'next_index': int}
):
    model.eval()
    device = model.device
    processed = 0
    all_generations = []
    wall_times = []

    for batch in tqdm(dataloader, disable=(get_rank() != 0), desc=f"Eval (len={gen_length}, steps={steps})"):
        start_time = time.time()
        input_ids = batch["input_ids"].to(device)
        gt_answers = batch["answers"]
        questions = batch["questions"]
        prompts = batch["prompts"]

        out = generate(
            model,
            input_ids,
            tokenizer,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=temperature,
            cfg_scale=cfg_scale,
            remasking="low_confidence",
        )

        texts = tokenizer.batch_decode(out[:, -gen_length:], skip_special_tokens=True, clean_up_tokenization_spaces=True)

        def _trim_eot(txt: str):
            for stop in ("<|eot_id|>", "<|endoftext|>"):
                i = txt.find(stop)
                if i >= 0:
                    return txt[:i]
            return txt

        texts = [_trim_eot(t) for t in texts]

        example_result = [
            {
                "question": questions[j],
                "prompt_input": prompts[j],
                "generations": texts[j],
                "ground_truth": gt_answers[j],
            }
            for j in range(len(gt_answers))
        ]
        all_generations.extend(example_result)

        processed += len(texts)
        wall_times.append(time.time() - start_time)

        # Print a random example for visibility
        if get_rank() == 0:
            idx = random.randint(0, len(questions) - 1)
            print(f"Question: {questions[idx]}")
            print("-" * 50)
            print("Generation:")
            print(texts[idx])
            print("-" * 50)
            print(f"Ground truth: {gt_answers[idx]}")

            # Update resume state (single GPU only)
            if state_path and get_world_size() == 1:
                next_index = resume_prefix + processed
                try:
                    with open(state_path, "w") as f:
                        json.dump({"next_index": int(next_index)}, f)
                except Exception:
                    pass

    avg_wall_time = sum(wall_times) / max(1, len(wall_times))
    return {
        "wall_time": avg_wall_time,
        "generations": all_generations,
        "total_processed": processed,
    }

# ------------------------- Main -------------------------

def main():
    init_seed(42)
    local_rank = setup_ddp_if_needed()

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--few_shot", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--dataset", type=str,
                        choices=["gsm8k", "math", "countdown", "sudoku", "logiqa", "gpqa", "gpqa_ext"],
                        default="gsm8k")
    parser.add_argument("--suffix", type=str, default="")
    parser.add_argument("--checkpoint_path", type=str, default="")
    parser.add_argument("--gen_length", type=int, default=128)
    parser.add_argument("--block_length", type=int, default=32)
    parser.add_argument("--diffusion_steps", type=int, default=None)  # respect CLI; default set below
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--cfg_scale", type=float, default=0.0)
    parser.add_argument("--add_reasoning", action="store_true")
    parser.add_argument("--dont_save", action="store_true")
    parser.add_argument("--output_dir", type=str, default="results/")
    parser.add_argument("--dont_use_box", action="store_true")
    parser.add_argument("--resume_state", type=str, default=None)  # path to JSON progress file
    args = parser.parse_args()

    if args.diffusion_steps is None:
        args.diffusion_steps = max(1, args.gen_length // 2)  # default only if user did not pass

    # Decide state path (per-job)
    os.makedirs(args.output_dir, exist_ok=True)
    if args.resume_state is None:
        args.resume_state = os.path.join(args.output_dir, "state.json")

    # Build / load model + tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model_path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(local_rank)

    if args.checkpoint_path:
        # attach LoRA
        model = PeftModel.from_pretrained(model, args.checkpoint_path, torch_dtype=torch.bfloat16).to(local_rank)
        if get_world_size() > 1:
            dist.barrier()
            for p in model.parameters():
                dist.broadcast(p.data, src=0)
            if get_rank() == 0:
                print(f"[ddp] Parameters synchronized across ranks.")

    # Dataset
    # per the repo, negative subsample means "use all"
    num_evals = {"gsm8k": -1, "math": -1, "countdown": 256, "sudoku": 256, "logiqa": -1, "gpqa": -1, "gpqa_ext": -1}
    dataset, collate = get_dataset(args.dataset, tokenizer, args.few_shot, add_reasoning=True, subsample=num_evals[args.dataset])

    total_len = len(dataset)
    if get_rank() == 0:
        print(f"evaluating {total_len} examples")
    use_ddp = (get_world_size() > 1)

    # Single-GPU mid-run resume: compute start index
    start_idx = 0
    if not use_ddp and os.path.exists(args.resume_state):
        try:
            with open(args.resume_state, "r") as f:
                start_idx = int(json.load(f).get("next_index", 0))
            start_idx = max(0, min(start_idx, total_len))
            if start_idx > 0 and get_rank() == 0:
                print(f"[resume] continuing {args.dataset} from index {start_idx}")
        except Exception:
            start_idx = 0

    # Slice dataset for single-GPU resume; otherwise use DDP sampler
    if not use_ddp and start_idx > 0:
        dataset = Subset(dataset, range(start_idx, total_len))
        sampler = None
        resume_prefix = start_idx
    else:
        resume_prefix = 0
        sampler = CustomDistributedSampler(dataset, shuffle=False) if use_ddp else None

    dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, collate_fn=collate)

    # Naming outputs
    if args.checkpoint_path:
        tail = Path(args.checkpoint_path.rstrip("/")).name  # e.g., checkpoint-1200
        parent = Path(args.checkpoint_path.rstrip("/")).parent.name
        model_name = f"{parent}_{tail}"
    else:
        model_name = "instruct" if "Instruct" in args.model_path else "base"

    if args.few_shot > 0:
        model_name += f"_fs{args.few_shot}"
    if args.suffix:
        model_name += f"_{args.suffix}"

    rank = get_rank()
    out_json = f"{args.output_dir}/{args.dataset}_{model_name}_{args.gen_length}_{args.diffusion_steps}_{rank}_generations.json"
    print(f"Saving generations to {out_json}")

    # Run evaluation
    metrics = evaluate(
        model,
        tokenizer,
        dataloader,
        gen_length=args.gen_length,
        block_length=args.block_length,
        steps=args.diffusion_steps,
        temperature=args.temperature,
        cfg_scale=args.cfg_scale,
        resume_prefix=resume_prefix,
        state_path=None if use_ddp else args.resume_state,
    )

    # Save outputs (rank 0 only in DDP)
    if (not args.dont_save) and (get_rank() == 0):
        with open(out_json, "w") as f:
            json.dump(
                {
                    "generations": metrics["generations"],
                    "metrics": {
                        "wall_time": metrics["wall_time"],
                        "total_processed": metrics["total_processed"],
                    },
                    "model_path": args.model_path,
                    "checkpoint_path": args.checkpoint_path,
                    "gen_length": args.gen_length,
                    "diffusion_steps": args.diffusion_steps,
                    "block_length": args.block_length,
                },
                f,
                indent=2,
            )
        # clear single-GPU resume file on success
        try:
            if not use_ddp and os.path.exists(args.resume_state):
                os.remove(args.resume_state)
        except Exception:
            pass

    cleanup_ddp_if_needed()


if __name__ == "__main__":
    main()

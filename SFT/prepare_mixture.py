# SFT/custom/prepare_mixture.py
"""
Build a mixed SFT dataset from GSM8K, LogiQA, AIME-2024, and GPQA-extended.

Examples
--------
# Classic weighted round-robin with caps + CoT+Final formatting
python prepare_mixture.py \
  --out_dir data/mix_v1 \
  --strategy round_robin \
  --weights gsm8k=1,logiqa=1,aime2024=3,gpqa_ext=3 \
  --max_per_dataset 100000 \
  --val_fraction 0.02 \
  --style cot_final

# Multinomial sampling to a target size, with temperature on weights
python prepare_mixture.py \
  --out_dir data/mix_temp07 \
  --strategy temperature --temperature 0.7 \
  --weights gsm8k=1,logiqa=1,aime2024=3,gpqa_ext=3 \
  --target_size 60000 --val_fraction 0.02 --style cot_final

# Exact per-dataset quotas (upsample with replacement if needed)
python prepare_mixture.py \
  --out_dir data/mix_exact \
  --strategy exact --exact_counts gsm8k=20000,logiqa=10000,aime2024=15000,gpqa_ext=15000 \
  --upsample_with_replacement \
  --style final_only

# Equalize counts (balanced) via round-robin ignoring weights
python prepare_mixture.py \
  --out_dir data/mix_balanced \
  --strategy round_robin --balanced \
  --val_fraction 0.02 --style cot_final
"""
import argparse, os, json, math, random, re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from datasets import load_dataset


# -------------------------
# Utilities & formatting
# -------------------------
def rng(seed: int) -> random.Random:
    r = random.Random()
    r.seed(seed)
    return r

SPACE_RE = re.compile(r"[ \t]+")

def norm_spaces(s: str) -> str:
    return SPACE_RE.sub(" ", (s or "").strip())

def make_math_prompt(problem: str) -> str:
    return (
        "You are a careful math solver.\n"
        "Solve the problem step by step and end with `Final: \\boxed{ANSWER}`.\n\n"
        f"Problem:\n{problem.strip()}\n"
    )

def make_mcq_prompt(qtext: str, options: List[str]) -> str:
    letters = "ABCD"
    opts = "\n".join([f"{letters[i]}) {options[i]}" for i in range(min(4, len(options)))])
    return (
        "You are a careful reasoner.\n"
        "Think briefly, then answer with `Final: <LETTER>`.\n\n"
        f"{qtext.strip()}\n\nOptions:\n{opts}\n"
    )

def entry(prompt: str, completion: str, src: str, meta: dict):
    # Ensure trailing newline for completion
    if not completion.endswith("\n"): completion = completion + "\n"
    return {"prompt": prompt, "completion": completion, "source": src, "meta": meta}

def finalize_answer_cot(answer_text: str, is_mcq_letter: bool) -> str:
    """
    Build a completion string. If CoT, we expect you've already
    inserted reasoning; this helper only appends a robust 'Final:'.
    """
    if is_mcq_letter:
        final = f"Final: {answer_text.strip().upper()}"
    else:
        # Math: put inside \boxed{...} if it isn't already
        a = answer_text.strip()
        if a.startswith("\\boxed{"):
            final = f"Final: {a}"
        else:
            final = f"Final: \\boxed{{{a}}}"
    return final

# -------------------------
# Loaders (robust fields)
# -------------------------
def load_gsm8k(split="train") -> List[dict]:
    ds = load_dataset("openai/gsm8k", "main", split=split)
    rows = []
    for r in ds:
        q = norm_spaces(r.get("question",""))
        sol = (r.get("answer","") or "").strip()
        prompt = make_math_prompt(q)
        # Use provided solution text as completion; also append explicit Final
        completion = (sol + "\n" + finalize_answer_cot(extract_boxed(sol), is_mcq_letter=False))
        rows.append(entry(prompt, completion, "gsm8k", {"id": r.get("id")}))
    print(f"[gsm8k] loaded={len(rows)}")
    return rows

def extract_boxed(sol: str) -> str:
    """
    Try to pull the boxed answer from GSM8K-style solutions;
    fallback to last number token.
    """
    m = re.search(r"\\boxed\{([^}]+)\}", sol)
    if m: return m.group(1).strip()
    # fallback: last integer/float
    nums = re.findall(r"-?\d+(?:\.\d+)?", sol)
    return nums[-1].strip() if nums else sol.strip()

def load_aime_2024(split="train") -> List[dict]:
    ds = load_dataset("HuggingFaceH4/aime_2024", split=split)
    rows = []
    for r in ds:
        prob = r.get("problem") or r.get("question") or ""
        ans = str(r.get("answer","")).strip()
        sol = (r.get("solution") or "").strip()
        prompt = make_math_prompt(prob)
        completion = (sol + "\n" + finalize_answer_cot(ans, is_mcq_letter=False))
        rows.append(entry(prompt, completion, "aime2024", {"id": r.get("problem_id")}))
    print(f"[aime2024] loaded={len(rows)}")
    return rows

def load_logiqa(split="train") -> List[dict]:
    """
    lucasmccabe/logiqa:
      context: str, query: str, options: list[str], correct_option: int (0..3)
      Some mirrors may provide 'answer' as a letter; we handle both.
    """
    ds = load_dataset("lucasmccabe/logiqa", split=split)
    rows, skipped = [], 0
    for r in ds:
        ctx = (r.get("context") or "").strip()
        q = (r.get("query") or r.get("question") or "").strip()
        options = r.get("options") or []
        letter = None
        idx = r.get("correct_option")
        if idx is not None:
            try:
                idx = int(idx)
                if 0 <= idx < len(options): letter = "ABCD"[idx]
            except Exception:
                pass
        if letter is None:
            a = (r.get("answer") or r.get("gold") or "").strip().upper()
            if a in ["A","B","C","D"]: letter = a
        if not q or not options or letter is None:
            skipped += 1; continue
        text = (ctx + "\n\n" if ctx else "") + q
        prompt = make_mcq_prompt(text, options)
        # No CoT provided; just a single-line Final
        completion = finalize_answer_cot(letter, is_mcq_letter=True)
        rows.append(entry(prompt, completion, "logiqa", {"id": r.get("id"), "gold": letter}))
    print(f"[logiqa] loaded={len(rows)} skipped={skipped}")
    return rows

def load_gpqa_extended(split="train") -> List[dict]:
    """
    sayantan0013/gpqa_extended:
      question: str, choices: list[str] len=4, answer: 'A'|'B'|'C'|'D'
    """
    ds = load_dataset("sayantan0013/gpqa_extended", split=split)
    rows, skipped = [], 0
    for r in ds:
        q = (r.get("question") or "").strip()
        options = r.get("choices") or []
        gold = (r.get("answer") or r.get("correct") or r.get("label") or "").strip().upper()
        if not q or len(options) < 4 or gold not in ["A","B","C","D"]:
            skipped += 1; continue
        prompt = make_mcq_prompt(q, options)
        completion = finalize_answer_cot(gold, is_mcq_letter=True)
        rows.append(entry(prompt, completion, "gpqa_ext", {"id": r.get("id"), "gold": gold}))
    print(f"[gpqa_ext] loaded={len(rows)} skipped={skipped}")
    return rows


# -------------------------
# Mixing strategies
# -------------------------
def rr_mix(buckets: Dict[str, List[dict]], weights: Dict[str,int], cap_each: Dict[str,int], R: random.Random):
    """Round-robin cycles honoring integer weights; stops when all caps exhausted."""
    keys = list(buckets.keys())
    # shuffle each bucket
    for k in keys: R.shuffle(buckets[k])
    idx = {k: 0 for k in keys}
    out = []
    counts = Counter()
    alive = True
    while alive:
        alive = False
        for k in keys:
            w = weights.get(k, 1)
            for _ in range(w):
                if idx[k] < min(cap_each[k], len(buckets[k])):
                    out.append(buckets[k][idx[k]]); idx[k]+=1; counts[k]+=1; alive=True
    R.shuffle(out)
    return out, counts

def multinomial_mix(buckets, weights, target_size, cap_each, R: random.Random):
    """Sample with replacement multinomially until target_size or all caps hit."""
    keys = list(buckets.keys())
    for k in keys: R.shuffle(buckets[k])
    probs = [max(0.0, float(weights.get(k,1))) for k in keys]
    s = sum(probs); probs = [p/s if s>0 else 1/len(keys) for p in probs]
    idx = {k: 0 for k in keys}
    out, counts = [], Counter()
    while len(out) < target_size and any(idx[k] < min(cap_each[k], len(buckets[k])) for k in keys):
        # pick dataset
        u = R.random(); cum=0.0; pick = None
        for k,p in zip(keys, probs):
            cum += p
            if u <= cum: pick = k; break
        if pick is None: pick = keys[-1]
        # take next example if available
        if idx[pick] < min(cap_each[pick], len(buckets[pick])):
            out.append(buckets[pick][idx[pick]]); idx[pick]+=1; counts[pick]+=1
    R.shuffle(out)
    return out, counts

def temperature_mix(buckets, weights, temperature, target_size, cap_each, R: random.Random):
    """Like multinomial, but reweight w_i by w_i^(1/T). T<1 sharpens, T>1 flattens."""
    keys = list(buckets.keys())
    for k in keys: R.shuffle(buckets[k])
    w = [max(1e-8, float(weights.get(k,1))) for k in keys]
    exps = [pow(x, 1.0/max(1e-8, float(temperature))) for x in w]
    s = sum(exps); probs = [e/s for e in exps]
    idx = {k: 0 for k in keys}
    out, counts = [], Counter()
    while len(out) < target_size and any(idx[k] < min(cap_each[k], len(buckets[k])) for k in keys):
        u = R.random(); cum=0.0; pick=None
        for k,p in zip(keys, probs):
            cum += p
            if u <= cum: pick = k; break
        if pick is None: pick = keys[-1]
        if idx[pick] < min(cap_each[pick], len(buckets[pick])):
            out.append(buckets[pick][idx[pick]]); idx[pick]+=1; counts[pick]+=1
    R.shuffle(out)
    return out, counts

def exact_quota_mix(buckets, quotas, upsample_with_replacement, R: random.Random):
    """Take exact counts per dataset; upsample with replacement if requested."""
    keys = list(buckets.keys())
    for k in keys: R.shuffle(buckets[k])
    out, counts = [], Counter()
    for k, q in quotas.items():
        src = buckets[k]
        if q <= len(src):
            out.extend(src[:q]); counts[k] = q
        else:
            out.extend(src)
            counts[k] = len(src)
            if upsample_with_replacement and len(src) > 0:
                needed = q - len(src)
                for _ in range(needed):
                    out.append(R.choice(src))
                counts[k] = q
    R.shuffle(out)
    return out, counts


# -------------------------
# Main
# -------------------------
def parse_kv(s: str) -> Dict[str,int]:
    d = {}
    if not s: return d
    for kv in s.split(","):
        k, v = kv.split("=")
        d[k.strip()] = int(v)
    return d

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--strategy", type=str, default="round_robin",
                    choices=["round_robin","multinomial","temperature","exact"])
    ap.add_argument("--weights", type=str, default="gsm8k=1,logiqa=1,aime2024=3,gpqa_ext=3",
                    help="Integer weights per dataset.")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="Temperature for 'temperature' strategy (T<1 sharpens).")
    ap.add_argument("--target_size", type=int, default=None,
                    help="Total examples for multinomial/temperature strategies.")
    ap.add_argument("--exact_counts", type=str, default=None,
                    help="Exact per-dataset counts for 'exact' strategy, e.g. gsm8k=20000,aime2024=10000,...")
    ap.add_argument("--upsample_with_replacement", action="store_true",
                    help="When exact count exceeds dataset size, allow sampling with replacement.")
    ap.add_argument("--max_per_dataset", type=int, default=10**9,
                    help="Hard cap per dataset before mixing.")
    ap.add_argument("--balanced", action="store_true",
                    help="If set with round_robin, ignore weights and balance datasets equally (up to caps).")
    ap.add_argument("--val_fraction", type=float, default=0.02)
    ap.add_argument("--val_size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--dedup_by", type=str, default="none", choices=["none","prompt","pair"],
                    help="Optional deduplication by normalized prompt or (prompt,completion) pair.")
    ap.add_argument("--style", type=str, default="cot_final", choices=["cot_final","final_only"],
                    help="Output style: 'cot_final' keeps any provided CoT and appends 'Final:'; 'final_only' keeps only 'Final:'.")
    args = ap.parse_args()

    R = rng(args.seed)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # Load individual datasets
    print("[load] datasets…")
    gsm = load_gsm8k("train")
    aime = load_aime_2024("train")
    logi = load_logiqa("train")
    gpqa = load_gpqa_extended("train")

    # Optionally strip CoT content to 'final_only'
    if args.style == "final_only":
        def strip_to_final(ex):
            # keep only Final: … line in completion
            lines = ex["completion"].splitlines()
            finals = [ln for ln in lines if ln.strip().lower().startswith("final:")]
            ex["completion"] = (finals[-1] if finals else lines[-1]) + "\n"
            return ex
        gsm = [strip_to_final(dict(x)) for x in gsm]
        aime = [strip_to_final(dict(x)) for x in aime]
        logi = [strip_to_final(dict(x)) for x in logi]
        gpqa = [strip_to_final(dict(x)) for x in gpqa]

    buckets = {"gsm8k": gsm, "aime2024": aime, "logiqa": logi, "gpqa_ext": gpqa}
    raw_counts = {k: len(v) for k, v in buckets.items()}

    # Apply per-dataset caps BEFORE mixing
    cap_each = {k: min(args.max_per_dataset, len(v)) for k, v in buckets.items()}
    for k in list(buckets.keys()):
        buckets[k] = buckets[k][: cap_each[k]]

    weights = parse_kv(args.weights)

    # Mixing
    print(f"[mix] strategy={args.strategy}")
    if args.strategy == "round_robin":
        if args.balanced:
            # equal weights = 1 for all present datasets
            eq = {k:1 for k in buckets.keys()}
            merged, picked = rr_mix(buckets, eq, cap_each, R)
        else:
            merged, picked = rr_mix(buckets, weights, cap_each, R)
    elif args.strategy == "multinomial":
        if args.target_size is None:
            raise SystemExit("--target_size is required for multinomial strategy.")
        merged, picked = multinomial_mix(buckets, weights, args.target_size, cap_each, R)
    elif args.strategy == "temperature":
        if args.target_size is None:
            raise SystemExit("--target_size is required for temperature strategy.")
        merged, picked = temperature_mix(buckets, weights, args.temperature, args.target_size, cap_each, R)
    elif args.strategy == "exact":
        quotas = parse_kv(args.exact_counts or "")
        if not quotas:
            raise SystemExit("--exact_counts is required for exact strategy.")
        # Validate keys
        for k in quotas.keys():
            if k not in buckets:
                raise SystemExit(f"Unknown dataset in exact_counts: {k}")
        merged, picked = exact_quota_mix(buckets, quotas, args.upsample_with_replacement, R)
    else:
        raise SystemExit(f"Unknown strategy: {args.strategy}")

    # Dedup if requested
    if args.dedup_by != "none":
        print(f"[dedup] mode={args.dedup_by}")
        seen = set(); keep = []
        for ex in merged:
            if args.dedup_by == "prompt":
                key = norm_spaces(ex["prompt"])
            else:
                key = norm_spaces(ex["prompt"]) + " ||| " + norm_spaces(ex["completion"])
            if key not in seen:
                seen.add(key); keep.append(ex)
        merged = keep

    # Shuffle & split
    R.shuffle(merged)
    if args.val_size is not None:
        n_val = min(args.val_size, len(merged)-1)
    else:
        n_val = max(1, int(len(merged) * float(args.val_fraction)))
    val = merged[:n_val]; train = merged[n_val:]

    # Write files
    def dump_jsonl(path: Path, rows: List[dict]):
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump_jsonl(out_dir / "train.jsonl", train)
    dump_jsonl(out_dir / "val.jsonl", val)

    manifest = {
        "seed": args.seed,
        "strategy": args.strategy,
        "weights": weights,
        "temperature": args.temperature,
        "target_size": args.target_size,
        "exact_counts": parse_kv(args.exact_counts or ""),
        "upsample_with_replacement": bool(args.upsample_with_replacement),
        "balanced": bool(args.balanced),
        "max_per_dataset": args.max_per_dataset,
        "val_fraction": args.val_fraction,
        "val_size": args.val_size,
        "style": args.style,
        "dedup_by": args.dedup_by,
        "counts_raw": raw_counts,
        "counts_capped": {k: cap_each[k] for k in cap_each},
        "counts_picked": {k: int(picked[k]) for k in picked},
        "train": len(train),
        "val": len(val),
        "schema": {"prompt":"str","completion":"str","source":"str","meta":"dict"},
    }
    with (out_dir / "manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)

    print(f"[ok] wrote {len(train)} train, {len(val)} val → {out_dir}")
    print("[picked]", manifest["counts_picked"])

if __name__ == "__main__":
    main()

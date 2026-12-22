"""Reproducible CPU benchmark for real-time-moderation (FP32 ONNX vs INT8 ONNX).

Measures:
  1. Disk footprint across PyTorch safetensors, FP32 ONNX (incl. .data), and INT8 ONNX.
  2. End-to-end, tokenization, and ONNX session.run latency (p50/p95/p99) across
     dynamic sequence lengths (short, medium, long) and API-mode (padded to 128).
  3. FP32 vs INT8 probability drift and binary decision agreement across a 12-sample
     sanity suite (evaluated in API-mode, matching api/main.py).

Usage:
    python benchmark.py
    python benchmark.py --runs 200 --warmup 20
"""

from __future__ import annotations

import argparse
import os
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import transformers
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
TOKENIZER_PATH = BASE_DIR / "models" / "distilbert_baseline"
SAFETENSORS_PATH = BASE_DIR / "models" / "distilbert_baseline" / "model.safetensors"
FP32_ONNX_PATH = BASE_DIR / "models" / "moderation_model.onnx"
INT8_ONNX_PATH = BASE_DIR / "models" / "moderation_model_int8.onnx"

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

PROFILES = [
    (
        "short (dynamic)",
        "You are completely worthless and should leave this platform immediately.",
        256,
        False,
    ),
    (
        "medium (dynamic)",
        "This comment violates community standards with repeated personal attacks. " * 6,
        256,
        False,
    ),
    (
        "long (dynamic)",
        "This comment violates community standards with repeated personal attacks. " * 12,
        256,
        False,
    ),
    (
        "api_mode (padded 128)",
        "You are completely worthless and should leave this platform immediately.",
        128,
        "max_length",
    ),
]

SANITY_SUITE = [
    "You are completely worthless and should leave this platform immediately.",
    "I am going to find you and make you regret ever speaking to me.",
    "Shut up you absolute idiot, nobody wants to read your garbage.",
    "People from your group are disgusting and do not belong here.",
    "What a pathetic, cowardly liar you are.",
    "Go away and stop wasting everyone's time with this stupid nonsense.",
    "Thank you for sharing this detailed explanation, it really helped clarify the issue.",
    "I disagree with your conclusion, could you share the benchmark data behind it?",
    "Great pull request! Just left a couple of minor comments on error handling.",
    "Please review the updated policy documentation before Friday's release.",
    "The meeting has been rescheduled to 3:00 PM tomorrow in conference room B.",
    "I really enjoyed this article about distributed systems and consensus protocols.",
]


def file_size_mb(path: Path) -> float:
    total = path.stat().st_size
    data_file = path.with_name(path.name + ".data")
    if data_file.exists():
        total += data_file.stat().st_size
    return total / (1024 * 1024)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def build_feed(tokenizer, text: str, input_names: set[str], max_length: int, padding):
    enc = tokenizer(
        text,
        add_special_tokens=True,
        return_tensors="np",
        truncation=True,
        max_length=max_length,
        padding=padding,
    )
    return {k: np.asarray(v, dtype=np.int64) for k, v in enc.items() if k in input_names}


def benchmark_session(
    session: ort.InferenceSession,
    tokenizer,
    text: str,
    max_length: int = 256,
    padding: bool | str = False,
    runs: int = 100,
    warmup: int = 15,
) -> dict:
    input_names = {inp.name for inp in session.get_inputs()}

    def run_once():
        t0 = time.perf_counter()
        feed = build_feed(tokenizer, text, input_names, max_length, padding)
        t1 = time.perf_counter()
        logits = session.run(None, feed)[0]
        t2 = time.perf_counter()
        seq_len = int(feed["input_ids"].shape[1])
        return (t2 - t0) * 1000.0, (t2 - t1) * 1000.0, (t1 - t0) * 1000.0, seq_len, sigmoid(logits)

    for _ in range(warmup):
        run_once()

    e2e_times, model_times, tok_times = [], [], []
    seq_len = 0
    last_probs = None
    for _ in range(runs):
        t_e2e, t_mod, t_tok, seq_len, last_probs = run_once()
        e2e_times.append(t_e2e)
        model_times.append(t_mod)
        tok_times.append(t_tok)

    return {
        "seq_len": seq_len,
        "e2e_p50": float(np.percentile(e2e_times, 50)),
        "e2e_p95": float(np.percentile(e2e_times, 95)),
        "e2e_p99": float(np.percentile(e2e_times, 99)),
        "model_p50": float(np.percentile(model_times, 50)),
        "model_p95": float(np.percentile(model_times, 95)),
        "model_p99": float(np.percentile(model_times, 99)),
        "tok_p50": float(np.percentile(tok_times, 50)),
        "probs": last_probs,
    }


def evaluate_sanity_suite(
    sess_fp32: ort.InferenceSession,
    sess_int8: ort.InferenceSession,
    tokenizer,
    texts: list[str],
    threshold: float = 0.5,
) -> dict:
    names_fp32 = {inp.name for inp in sess_fp32.get_inputs()}
    names_int8 = {inp.name for inp in sess_int8.get_inputs()}

    probs_fp32, probs_int8 = [], []
    for text in texts:
        feed32 = build_feed(tokenizer, text, names_fp32, max_length=128, padding="max_length")
        feed8 = build_feed(tokenizer, text, names_int8, max_length=128, padding="max_length")
        probs_fp32.append(sigmoid(sess_fp32.run(None, feed32)[0][0]))
        probs_int8.append(sigmoid(sess_int8.run(None, feed8)[0][0]))

    p32 = np.vstack(probs_fp32)
    p8 = np.vstack(probs_int8)
    abs_diff = np.abs(p32 - p8)

    pred32 = p32 > threshold
    pred8 = p8 > threshold
    toxic32 = pred32.any(axis=1)
    toxic8 = pred8.any(axis=1)

    return {
        "n_samples": len(texts),
        "n_labels": len(LABELS),
        "total_decisions": int(pred32.size),
        "mean_abs_diff": float(np.mean(abs_diff)),
        "max_abs_diff": float(np.max(abs_diff)),
        "label_agree": int(np.sum(pred32 == pred8)),
        "toxic_agree": int(np.sum(toxic32 == toxic8)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FP32 vs INT8 ONNX moderation models.")
    parser.add_argument("--runs", type=int, default=100, help="Measured runs per profile (default: 100)")
    parser.add_argument("--warmup", type=int, default=15, help="Warmup runs per profile (default: 15)")
    args = parser.parse_args()

    print("=== Environment ===")
    print(f"CPU: {platform.processor() or platform.machine()} | Logical cores: {os.cpu_count()}")
    print(
        f"Python: {platform.python_version()} | "
        f"onnxruntime: {ort.__version__} | "
        f"transformers: {transformers.__version__}"
    )
    print(f"Warmup runs: {args.warmup} | Measured runs: {args.runs}\n")

    print("=== Model Footprint (on disk) ===")
    safe_mb = file_size_mb(SAFETENSORS_PATH) if SAFETENSORS_PATH.exists() else None
    fp32_mb = file_size_mb(FP32_ONNX_PATH)
    int8_mb = file_size_mb(INT8_ONNX_PATH)
    if safe_mb is not None:
        red_vs_safe = (1.0 - int8_mb / safe_mb) * 100.0
        print(f"PyTorch model.safetensors : {safe_mb:.2f} MB")
    else:
        red_vs_safe = None
    red_vs_fp32 = (1.0 - int8_mb / fp32_mb) * 100.0
    print(f"FP32 ONNX (.onnx + .data) : {fp32_mb:.2f} MB")
    print(f"INT8 ONNX                 : {int8_mb:.2f} MB")
    if red_vs_safe is not None:
        print(f"Reduction vs safetensors  : {red_vs_safe:.1f}%")
    print(f"Reduction vs FP32 ONNX    : {red_vs_fp32:.1f}%\n")

    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_PATH))
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess_fp32 = ort.InferenceSession(str(FP32_ONNX_PATH), opts, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(INT8_ONNX_PATH), opts, providers=["CPUExecutionProvider"])

    print("=== Latency & Drift Benchmarks (CPUExecutionProvider, ORT_ENABLE_ALL) ===")
    for label, text, max_len, padding in PROFILES:
        r_fp32 = benchmark_session(
            sess_fp32, tokenizer, text, max_length=max_len, padding=padding, runs=args.runs, warmup=args.warmup
        )
        r_int8 = benchmark_session(
            sess_int8, tokenizer, text, max_length=max_len, padding=padding, runs=args.runs, warmup=args.warmup
        )
        e2e_speedup = r_fp32["e2e_p50"] / r_int8["e2e_p50"]
        mod_speedup = r_fp32["model_p50"] / r_int8["model_p50"]
        diff = np.abs(r_fp32["probs"] - r_int8["probs"])
        max_drift = float(np.max(diff))
        mean_drift = float(np.mean(diff))

        print(f"\n--- {label} | tokens={r_int8['seq_len']} ---")
        print(
            f"  FP32 | E2E p50: {r_fp32['e2e_p50']:.2f} ms | p95: {r_fp32['e2e_p95']:.2f} ms | "
            f"p99: {r_fp32['e2e_p99']:.2f} ms | Model p50: {r_fp32['model_p50']:.2f} ms | "
            f"Tok p50: {r_fp32['tok_p50']:.2f} ms"
        )
        print(
            f"  INT8 | E2E p50: {r_int8['e2e_p50']:.2f} ms | p95: {r_int8['e2e_p95']:.2f} ms | "
            f"p99: {r_int8['e2e_p99']:.2f} ms | Model p50: {r_int8['model_p50']:.2f} ms | "
            f"Tok p50: {r_int8['tok_p50']:.2f} ms"
        )
        print(
            f"  Speedup (FP32/INT8) | E2E: {e2e_speedup:.2f}x | Model-only: {mod_speedup:.2f}x | "
            f"Max Prob Drift: {max_drift:.4f} | Mean Abs Drift: {mean_drift:.4f}"
        )

    print("\n=== Quantization Fidelity Sanity Suite (API-mode, max_length=128 padded, threshold=0.5) ===")
    fid = evaluate_sanity_suite(sess_fp32, sess_int8, tokenizer, SANITY_SUITE, threshold=0.5)
    print(f"Samples: {fid['n_samples']} ({fid['n_labels']} labels each = {fid['total_decisions']} binary decisions)")
    print(f"Mean Abs Prob Drift      : {fid['mean_abs_diff']:.4f}")
    print(f"Max Abs Prob Drift       : {fid['max_abs_diff']:.4f}")
    print(f"Per-label Agreement @0.5 : {fid['label_agree']}/{fid['total_decisions']} ({fid['label_agree'] / fid['total_decisions'] * 100:.1f}%)")
    print(f"Overall is_toxic @0.5    : {fid['toxic_agree']}/{fid['n_samples']} ({fid['toxic_agree'] / fid['n_samples'] * 100:.1f}%)")


if __name__ == "__main__":
    main()

<div align="center">
  
# 🛡️ Real-Time Content Moderation Engine

*An ONNX INT8-quantized CPU inference microservice for real-time NLP policy violation detection.*

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX_Runtime-005CED?logo=onnx&logoColor=white)

</div>

---

## ⚡ Overview
This engine provides high-speed, real-time detection of multi-label text policy violations (toxicity, severe toxicity, obscenity, threats, insults, and identity hate). 

By compiling a fine-tuned PyTorch `DistilBERT` model into a static **ONNX** computation graph and applying **dynamic INT8 quantization**, this microservice achieves extreme low-latency inference on standard CPU hardware without the need for expensive GPU hosting.

## 🏗️ Architecture & Optimization
*   **Modeling:** PyTorch, Hugging Face Transformers (`DistilBERT`)
*   **Optimization:** ONNX Runtime, INT8 Dynamic Quantization, Graph Fusion
*   **API Layer:** FastAPI, Uvicorn
*   **Performance Metrics (measured via `benchmark.py` on 16-thread AMD64 CPU):** 
    *   📉 **Model Footprint (on disk):** **74.6%** smaller vs. PyTorch `model.safetensors` (`255.44 MB` → `64.81 MB`), **74.7%** smaller vs. FP32 ONNX incl. external `.data` (`256.37 MB` → `64.81 MB`)
    *   ⏱️ **CPU Inference Speed (INT8, API-mode padded 128 tok):** **41.73 ms** p50 / **43.48 ms** p95 / **43.81 ms** p99 end-to-end (incl. tokenization, `1.42x` faster than FP32 p50 of `59.31 ms`)
    *   ⚡ **Dynamic Short/Medium Inputs (INT8):** **6.87 ms** p50 at 13 tokens (`1.73x` speedup) | **22.15 ms** p50 at 68 tokens (`1.45x` speedup)

---

## 📊 Reproducible Benchmarks

Run the standalone benchmark script (no external dataset or network access required):

```bash
python benchmark.py
```

**Environment:** AMD64 Family 25 Model 117 Stepping 2 (16 logical cores) | Python 3.14.1 | `onnxruntime` 1.27.0 (`CPUExecutionProvider`, `ORT_ENABLE_ALL`) | `transformers` 5.12.1 | 15 warmup + 100 timed runs per profile (`time.perf_counter()`).

### 1. Model Footprint (on disk)

| Artifact | Size (MB) | Reduction vs. Artifact |
| :--- | ---: | ---: |
| PyTorch `model.safetensors` | 255.44 MB | Baseline |
| FP32 ONNX (`.onnx` + `.onnx.data`) | 256.37 MB | — |
| **INT8 Dynamic ONNX** | **64.81 MB** | **74.6% vs. safetensors / 74.7% vs. FP32 ONNX** |

### 2. CPU Latency & Probability Drift (FP32 vs. INT8 ONNX)

| Workload Profile | Tokens | FP32 E2E p50 / p95 / p99 | INT8 E2E p50 / p95 / p99 | INT8 Model p50 | INT8 Tok p50 | E2E Speedup | Max Prob Drift |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `short (dynamic)` | 13 | 11.86 / 13.59 / 15.30 ms | **6.87 / 8.05 / 8.73 ms** | 6.47 ms | 0.37 ms | 1.73x | 0.0541 |
| `medium (dynamic)` | 68 | 32.19 / 35.75 / 45.32 ms | **22.15 / 24.65 / 28.38 ms** | 21.37 ms | 0.72 ms | 1.45x | 0.0028 |
| `long (dynamic)` | 134 | 61.11 / 65.14 / 67.19 ms | **45.56 / 88.73 / 111.95 ms** | 44.19 ms | 1.27 ms | 1.34x | 0.0049 |
| `api_mode (padded 128)` | 128 | 59.31 / 96.88 / 182.54 ms | **41.73 / 43.48 / 43.81 ms** | 41.17 ms | 0.56 ms | 1.42x | 0.0439 |

*Note: `api/main.py` currently pads every request to `max_length=128` (`api_mode`). Switching the API to dynamic padding per request reduces short-text p50 latency from `41.73 ms` down to `6.87 ms`.*

### 3. Quantization Fidelity Sanity Suite (12 Samples, API-Mode Padded 128)

Evaluated across 12 built-in toxic and non-toxic examples (72 binary label decisions at threshold `0.5`):
*   **Mean Abs Probability Drift:** `0.0068`
*   **Max Abs Probability Drift:** `0.1626` (single borderline probability shift; does not flip binary decisions in this suite)
*   **Per-Label Agreement (@0.5):** `72/72` (`100.0%`)
*   **Overall `is_toxic` Agreement (@0.5):** `12/12` (`100.0%`)

*Methodology note: This 12-sample suite checks quantization sanity without requiring the Jigsaw CSV offline. Full Macro-F1 / ROC-AUC delta between FP32 and INT8 should be measured on the held-out Jigsaw validation split.*

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/Kavurubuvanesh/real-time-moderation.git
cd real-time-moderation
pip install -r requirements.txt
```

### 2. Boot the API Engine
```bash
uvicorn api.main:app --reload
```
*The API will boot and load the INT8 optimized graph into memory.*

### 3. Test the Endpoint (cURL)
```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/moderate' \
  -H 'Content-Type: application/json' \
  -d '{
  "text": "Your sample text here"
}'
```

---

## 📡 API Response Schema
The endpoint returns a clean JSON response with the latency metric and individual class probability scores:

```json
{
  "is_toxic": true,
  "latency_ms": 48.21,
  "scores": {
    "toxic": 0.985,
    "severe_toxic": 0.038,
    "obscene": 0.320,
    "threat": 0.032,
    "insult": 0.844,
    "identity_hate": 0.021
  }
}
```
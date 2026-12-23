<div align="center">

# From Static Compression to Query-Adaptive Representation for Efficient Visual Document Retrieval

**Ao Zhou**<sup>1</sup>, **Zechen Sun**<sup>2*</sup>, **Zhiwei Jiang**<sup>1†</sup>, **Zifeng Cheng**<sup>1</sup>, **Haoru Chen**<sup>3</sup>, **Qing Gu**<sup>1</sup>

<sup>1</sup>Nanjing University &nbsp;&nbsp; <sup>2</sup>Soochow University &nbsp;&nbsp; <sup>3</sup>Independent Researcher

<sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Corresponding author: `jzw@nju.edu.cn`

[![Conference](https://img.shields.io/badge/ICLR-2027-blue.svg)](#citation)
[![Python](https://img.shields.io/badge/Python-3.9%2B-green.svg)](#installation)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## Overview

Multi-vector visual document retrieval models (e.g., **Jina Embeddings v4**, **ColQwen3-4B**, **Nemotron ColEmbed-3B**) localize fine-grained evidence across text, tables, charts, and spatial layouts via late interaction (`MaxSim`), but storing hundreds of visual embeddings per page creates severe memory and latency bottlenecks. Existing pruning and merging approaches commit to a **single query-agnostic compressed representation** during offline indexing, attenuating query-specific semantic cues under aggressive compression ($\rho \in \{0.10, 0.05\}$).

We propose **Query-Conditioned Reconstruction (QCR)**, a **training-free** framework that decouples offline index storage from online query-time representation:

<p align="center">
  <img src="assets/overview.png" alt="Overview of Query-Conditioned Reconstruction (QCR)" width="96%" />
</p>
<p align="center">
  <em>Figure 2: Overview of Query-Conditioned Reconstruction (QCR). Each page is encoded into a Compact Residual Memory during offline indexing. At retrieval time, query-relevant groups are selectively activated and reconstructed in closed form, followed by Budgeted MaxSim Coverage to produce a compact query-specific page representation for late-interaction scoring.</em>
</p>

### Key Components
1. **Compact Residual Memory (Section 2.1, Eq. 1–3)**: Augments static group representatives $\mathbf{c}_i, \boldsymbol{\mu}_i$ with a shared orthonormal low-rank residual basis $\mathbf{U} \in \mathbb{R}^{d \times r}$, per-group diagonal second-order residual statistics $\boldsymbol{\lambda}_i$, and empirical whitened trust radii $\tau_i$ — all strictly accounted inside the matched byte-level storage budget $\rho$.
2. **Residual-Aware Activation & Analytical Reconstruction (Section 2.2.1, Eq. 4–5)**: Estimates each group's reconstruction potential via a tangent-space cosine-aware score $\bar{h}_i(\mathbf{q}_t)$, activates only the Top-$K$ groups per query token, and reconstructs query-conditioned vectors $\mathbf{z}_i(\beta^*, \mathbf{q}_t)$ using the exact closed-form optimal step size $\beta^* \in [0, 1]$.
3. **Budgeted MaxSim Coverage (Section 2.2.2–2.2.3, Eq. 6–8)**: Greedily selects at most $B = M$ complementary vectors from the candidate pool $\mathcal{V}(Q)$ to directly maximize the late-interaction `MaxSim` coverage objective, matching the online interaction budget of static compression.

---

## Supported Backbones & Benchmarks

### Multi-Vector Retrieval Backbones & Downstream QA Model

| Alias in Code | Paper Name | Hugging Face Model ID | Native Interface |
|---|---|---|---|
| `jina-v4` / `jina-3.8b` | jina-3.8B (Jina-v4) | [`jinaai/jina-embeddings-v4`](https://huggingface.co/jinaai/jina-embeddings-v4) | `encode_images` / `encode_texts(..., vector_type="multi_vector")` |
| `colqwen3` / `colqwen3-4b` | ColQwen3-4B | [`TomoroAI/tomoro-colqwen3-embed-4b`](https://huggingface.co/TomoroAI/tomoro-colqwen3-embed-4b) | `AutoProcessor` (`process_images` / `process_texts`) + `AutoModel` |
| `colembed` / `nemotron-colembed-3b` | Nemotron ColEmbed-3B | [`nvidia/llama-nemotron-colembed-vl-3b-v2`](https://huggingface.co/nvidia/llama-nemotron-colembed-vl-3b-v2) | `forward_images` / `forward_queries` |
| `Qwen25VLQAModel` | Qwen2.5-VL-7B-Instruct | [`Qwen/Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | Frozen downstream evidence-guided QA reader |

### Benchmarks & Baselines

- **Benchmarks**:
  - **ViDoRe v1** (10 subsets under `vidore/*`: `arxivqa`, `docvqa`, `infovqa`, `tabfquad`, `tatdqa`, `shiftproject`, `synthetic_ai`, `synthetic_energy`, `synthetic_gov`, `synthetic_health`)
  - **ViDoRe v2** (4 BEIR subsets under `vidore/*`: `esg_reports_v2`, `biomedical_lectures_v2`, `economics_reports_v2`, `esg_reports_human_v2`)
  - **MMLongBench-Doc** (`yubo2333/MMLongBench-Doc`) — mapped to 4 evidence categories (`Single-Evidence`, `Multi-Evidence`, `Cross-Page`, `Compositional`)
  - **LongDocURL** (`dengchao/LongDocURL`) — mapped to the same 4 evidence categories
- **Implemented Baselines** (`qcr/baselines/`): `Full Index`, `SAP` (Pruning), `Visual-Cues` (Pruning), `Semantic Clustering` (Merging), `AnchorFold` (Focus-then-Fold), and `Sculpting` (Prune-then-Merge).

---

## Installation

```bash
git clone https://github.com/your-org/QCR.git
cd QCR

# 1. Core QCR engine only (NumPy + Pillow; runs CPU demo & unit tests immediately)
pip install -e .

# 2. Full installation with PyTorch, Transformers, Datasets, PDF rendering, and Qwen2.5-VL QA
pip install -r requirements.txt
```

---

## Quickstart

### 1. Instant CPU Demo (No GPU / Model Download Required)

Run the self-contained demo to inspect matched byte-level storage accounting ($\rho = 0.05$), QCR vs. all 5 static baselines, and the 4-stage progressive ablation:

```bash
python3 scripts/demo.py
```

### 2. Using QCR with Any of the Three Pretrained Backbones

```python
from PIL import Image
from qcr import QCRConfig, QCRRetriever
from qcr.models import build_retriever

# Choose any of: "jina-v4", "colqwen3", "colembed"
encoder = build_retriever("colqwen3", device="cuda", dtype="bf16")

pages = [Image.open("page_1.png"), Image.open("page_2.png")]
page_embeddings = encoder.encode_images(pages, batch_size=4)
query_embeddings = encoder.encode_queries(["What was the revenue growth in 2026 compared with 2025?"])

# Offline indexing under matched 0.05x byte-level storage budget
config = QCRConfig(storage_ratio=0.05, explained_energy=0.85, trust_quantile=0.90, top_k=4)
retriever, offline_sec = QCRRetriever.from_embeddings(
    page_embeddings,
    config=config,
    page_ids=["page_1", "page_2"],
)
print(retriever.storage_summary())

# Online query-conditioned retrieval
result = retriever.retrieve(query_embeddings[0], top_k=5)
print("Ranked pages:", result.page_ids, "Scores:", result.scores, f"({result.latency_ms:.2f} ms)")

# Save & reload compact residual memory index (.npz)
retriever.save_index("./outputs/qcr_index")
loaded_retriever = QCRRetriever.load_index("./outputs/qcr_index")
```

### 3. Loading Datasets

```python
from qcr.datasets import load_benchmark

# ViDoRe v1 & v2 (from Hugging Face)
v1_arxiv = load_benchmark("vidore_v1", subset="arxivqa")
v2_esg = load_benchmark("vidore_v2", subset="esg_reports_v2")

# MMLongBench-Doc & LongDocURL (HF annotations + local PDF directory)
mmlong = load_benchmark("mmlongbench_doc", pdf_dir="/path/to/MMLongBench-Doc/documents")
longdoc = load_benchmark("longdocurl", pdf_dir="/path/to/LongDocURL/pdfs")
```

---

## Reproducing Paper Experiments

```bash
# 1. Extract and cache multi-vector embeddings for any backbone & benchmark
python3 scripts/extract_embeddings.py \
    --backbone colqwen3 \
    --dataset vidore_v1 \
    --subset arxivqa \
    --outdir ./cache/embeddings

# 2. Main retrieval evaluation across storage ratios (Figure 3, Table 1, Table 5)
python3 scripts/run_retrieval.py \
    --dataset cached \
    --cache-dir ./cache/embeddings/colqwen3_vidore_v1_arxivqa \
    --ratios 0.50 0.20 0.10 0.05 \
    --out-json ./outputs/vidore_v1_colqwen3.json

# 3. Evidence-guided downstream QA with frozen Qwen2.5-VL-7B-Instruct (Table 2 & 3)
python3 scripts/run_downstream_qa.py \
    --dataset mmlongbench_doc \
    --pdf-dir /path/to/MMLongBench-Doc/documents \
    --backbone colqwen3 \
    --storage-ratio 0.05 \
    --run-vlm-qa

# 4. Progressive ablation study (Figure 6) & Heterogeneity analysis H(P) (Table 4)
python3 scripts/run_ablation.py --storage-ratio 0.05
python3 scripts/run_heterogeneity.py --storage-ratio 0.10
```

---

## Main Results Summary

### Recall@5 (%) under Aggressive Compression ($\rho = 0.05$, Table 1)

| Dataset | Backbone | Full Index | SAP | Visual-Cues | Sem. Clust. | AnchorFold | Sculpting | **Ours (QCR)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **ViDoRe v1** | jina-3.8B | 92.6 | 76.4 | 74.8 | 79.0 | 81.3 | 79.3 | **85.7** |
| | ColQwen3-4B | 95.1 | 82.9 | 79.3 | 82.5 | 85.0 | 86.1 | **88.9** |
| | ColEmbed-3B | 96.0 | 83.2 | 81.9 | 84.4 | 86.2 | 86.5 | **90.1** |
| **ViDoRe v2** | jina-3.8B | 87.3 | 68.2 | 65.8 | 71.7 | 73.2 | 75.0 | **79.1** |
| | ColQwen3-4B | 92.3 | 71.7 | 68.3 | 72.1 | 77.0 | 78.8 | **82.6** |
| | ColEmbed-3B | 91.8 | 69.3 | 69.9 | 75.2 | 78.4 | 80.9 | **84.0** |

### Efficiency–Fidelity Trade-off on ViDoRe v1 with ColQwen3-4B ($\rho = 0.05$, Table 5)

| Method | Storage | Offline Lat. | Online Lat. | NDCG@5 Ret. (%) | Recall@5 (%) |
|---|---:|---:|---:|---:|---:|
| Full Index | 1.00× | 0.47 s | 44.8 ms | 100.0 | 95.1 |
| SAP | 0.05× | 0.50 s | 6.8 ms | 86.4 | 82.9 |
| Visual-Cues | 0.05× | 0.44 s | 5.7 ms | 75.8 | 78.6 |
| Semantic Clustering | 0.05× | 0.56 s | 7.3 ms | 91.5 | 82.8 |
| AnchorFold | 0.05× | 0.77 s | 10.1 ms | 91.6 | 85.0 |
| Sculpting | 0.05× | 0.70 s | 8.0 ms | 93.0 | 86.1 |
| **Ours (QCR)** | **0.05×** | **0.64 s** | **10.2 ms** | **94.6** | **88.9** |

---

## Repository Structure

```text
QCR/
├── assets/
│   └── overview.png                # Main architecture figure (Figure 2)
├── configs/
│   ├── default.yaml                # QCR hyperparameters & storage budget settings
│   ├── vidore_v1.yaml              # ViDoRe v1 suite configuration
│   ├── vidore_v2.yaml              # ViDoRe v2 suite configuration
│   └── downstream_qa.yaml          # MMLongBench-Doc & LongDocURL + Qwen2.5-VL config
├── qcr/
│   ├── config.py                   # QCRConfig, EvalConfig, YAML/JSON loader
│   ├── core/
│   │   ├── storage.py              # Byte-level StorageAccountant matching Full-Index ratio rho
│   │   ├── clustering.py           # Per-page Spherical K-Means / K-Means / Hierarchical grouping
│   │   ├── memory.py               # CompactResidualMemory (Eq. 1-3) + .npz serialization
│   │   ├── reconstruction.py       # Tangent-space activation (Eq. 4) & closed-form beta* (Eq. 5)
│   │   ├── coverage.py             # Greedy Budgeted MaxSim Coverage (Eq. 6-8)
│   │   └── engine.py               # QCRCompressor & QCRRetriever
│   ├── baselines/
│   │   ├── full_index.py           # Uncompressed Full Index
│   │   ├── pruning.py              # SAP & Visual-Cues pruning
│   │   ├── merging.py              # Semantic Clustering & AnchorFold
│   │   └── sculpting.py            # Sculpting (Prune-then-Merge)
│   ├── models/
│   │   ├── base.py                 # BaseMultiVectorRetriever & MockMultiVectorRetriever
│   │   ├── jina_v4.py              # jinaai/jina-embeddings-v4 interface
│   │   ├── colqwen3.py             # TomoroAI/tomoro-colqwen3-embed-4b interface
│   │   ├── nemotron_colembed.py    # nvidia/llama-nemotron-colembed-vl-3b-v2 interface
│   │   └── qa_qwen25vl.py          # Qwen/Qwen2.5-VL-7B-Instruct downstream QA interface
│   ├── datasets/
│   │   ├── vidore.py               # ViDoRe v1 (10 subsets) & ViDoRe v2 (4 subsets)
│   │   ├── mmlongbench.py          # MMLongBench-Doc + 4-category evidence classifier
│   │   ├── longdocurl.py           # LongDocURL + 4-category evidence classifier
│   │   └── synthetic.py            # Offline synthetic VDR benchmark for demos & CI
│   └── evaluation/
│       ├── metrics.py              # NDCG@5 Retention, Capped Recall@5, ER@5, QA Acc, Pair-SR
│       ├── heterogeneity.py        # Page heterogeneity H(P) & tertile evaluation (Table 4)
│       └── runner.py               # Unified comparative & progressive ablation runner
├── scripts/
│   ├── demo.py                     # Instant CPU quickstart demo
│   ├── extract_embeddings.py       # Offline embedding extraction & caching
│   ├── run_retrieval.py            # Main retrieval evaluation across storage ratios
│   ├── run_downstream_qa.py        # Evidence retrieval + Qwen2.5-VL downstream QA
│   ├── run_ablation.py             # 4-stage progressive ablation (Figure 6)
│   └── run_heterogeneity.py        # Heterogeneity H(P) tertile analysis (Table 4)
└── tests/                          # Unit & end-to-end verification tests
```

---

## Testing

```bash
python3 -m unittest discover -s tests -v
```

---

## Citation

If you find this code or paper useful in your research, please cite:

```bibtex
@inproceedings{zhou2027qcr,
  title     = {From Static Compression to Query-Adaptive Representation for Efficient Visual Document Retrieval},
  author    = {Zhou, Ao and Sun, Zechen and Jiang, Zhiwei and Cheng, Zifeng and Chen, Haoru and Gu, Qing},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

<p align="center">
  <img src="assets/s2prune_logo.png" alt="S²Prune" width="240">
</p>

<h1 align="center">
  ✂️ S²Prune: Spatially Structured Visual Token Pruning for Multimodal Large Language Models
</h1>

<p align="center">
  <em>A training-free visual token pruning method that preserves spatial coverage, adapts token density to local structure, and selects informative local representatives.</em>
</p>

<p align="center">
  <strong>Yuanyuan Jia · Shunpu Tang · Qianqian Yang</strong><br>
  Zhejiang University
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.01224"><strong>📄&nbsp;Paper</strong></a> &nbsp;
  <a href="https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct"><strong>🤗&nbsp;Model</strong></a> &nbsp;
  <a href="#quick-start"><strong>🚀&nbsp;Quick&nbsp;Start</strong></a> &nbsp;
  <a href="docs/evaluation.md"><strong>📋&nbsp;Evaluation</strong></a>
</p>

## 📰 News

🔥 **S²Prune has been accepted to WACV 2027!**

## 👁️ Overview <a id="overview"></a>

Visual token pruning reduces the inference cost of multimodal large language models. However, importance- and diversity-based selection can concentrate tokens in particular parts of an image, while uniform spatial sampling can miss fine local details. **S²Prune preserves broad spatial coverage while allocating more tokens to structurally rich regions.**

![Comparison of importance-based, diversity-based, spatial-based, and S²Prune structure-adaptive token selection](assets/s2prune_comparison.png)

S²Prune separates **where to spend the token budget** from **which local tokens to retain**. It first allocates tokens using regional Laplacian variation, then selects local representatives using **Early Representation Change (ERC)** from the first decoder block. The method requires **no additional training or learned selector**.

![S²Prune framework: structural-density allocation and response-aware local sampling, followed by physical sequence pruning](assets/s2prune_framework.png)

1. **Allocate.** Give every coarse region at least one token, then distribute the remaining budget according to local structural complexity.
2. **Select.** Partition each region into local cells and retain the token with the highest ERC score in each cell.
3. **Compact.** Shorten the sequence after decoder Layer 0, preserving token order, M-RoPE coordinates, and all text and special tokens.

See the [method guide](docs/method.md) for the allocation rule, selection score, and implementation details.

## 📊 Results

> **Keep 32 of 576 visual tokens and retain 79.3% of full-model performance.**<br>S²Prune removes 94.4% of visual tokens before the remaining decoder layers.

Results on **Qwen2.5-VL-7B-Instruct**, as reported in [Table 1 and supplementary Table S2 of the paper](https://arxiv.org/html/2609.01224v1#S4.T1):

| Visual tokens | Token reduction | Average score ↑ | Performance retained ↑ |
| :--- | ---: | ---: | ---: |
| 576 · Full model | — | 68.9 | 100.0% |
| 192 | 66.7% | 65.9 | 95.5% |
| 128 | 77.8% | 64.0 | 92.1% |
| 64 | 88.9% | 60.6 | 87.0% |
| **32** | **94.4%** | **55.9** | **79.3%** |

Average score follows the paper's ten-benchmark protocol, with MME divided by 28. Performance retained is the mean of the ten pruned-to-full score ratios. The paper uses local reference-match scoring for MM-Vet; see the [evaluation guide](docs/evaluation.md#outputs-and-scoring) for official scoring.

## ⚙️ Setup <a id="installation"></a>

### 🏝️ Environment

The reported environment uses **Python 3.8.10**, **CUDA 12.1**, **PyTorch 2.4.1**, and **Transformers 4.49.0**. Use the pinned [requirements](requirements.txt) to match the released Qwen decoder and cache APIs.

```bash
git clone https://github.com/yuanyuanjia71-spec/S2Prune.git
cd S2Prune

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

### 📦 Model

The released implementation supports [**Qwen2.5-VL-7B-Instruct**](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct). Set its Hugging Face model ID, or use a local checkpoint path:

```bash
export MODEL_PATH="Qwen/Qwen2.5-VL-7B-Instruct"
```

Inputs are resized to **672 × 672**, producing **576** decoder-visible visual tokens. The supported budgets are **32, 64, 128, and 192**; their coarse grids and other protocol settings are recorded in [configs/qwen2_5_vl_7b.json](configs/qwen2_5_vl_7b.json).

### 🚀 Quick Start <a id="quick-start"></a>

Run one image through all four token budgets:

```bash
python scripts/smoke_test.py \
  --model-path "$MODEL_PATH" \
  --image /path/to/example.jpg \
  --device cuda:0
```

The smoke test checks token counts, uniqueness, and order, then verifies that generation completes.

<details>
<summary>Expected token-count checks</summary>

```text
PASS B=32 grid=4x4 visual=576->32 ...
PASS B=64 grid=5x5 visual=576->64 ...
PASS B=128 grid=8x8 visual=576->128 ...
PASS B=192 grid=9x9 visual=576->192 ...
```

</details>

## 📋 Evaluation <a id="evaluation"></a>

### 📊 Data

Model weights and benchmark datasets are downloaded separately. The evaluator supports these data interfaces:

| Data interface | Benchmarks |
| :--- | :--- |
| Native dataset loaders | VQAv2, TextVQA, VizWiz, MMBench, ScienceQA, POPE, MME |
| Normalized JSON/JSONL manifests | MMMU, GQA, MM-Vet |

Use `--dataset MMVet` for MM-Vet. See the [evaluation guide](docs/evaluation.md) for data layouts, manifest fields, default splits, and benchmark-specific scoring.

### 🖥️ Run a benchmark

Evaluate **MMBench** while retaining **64 visual tokens**:

```bash
python scripts/evaluate.py \
  --model-path "$MODEL_PATH" \
  --dataset MMBench \
  --data-root /path/to/MMBench \
  --split dev \
  --mmbench-lang en \
  --budget 64 \
  --device cuda:0 \
  --output-dir outputs/mmbench_en_b64
```

Change `--budget` to `32`, `128`, or `192` to evaluate another token budget. All options are listed by `python scripts/evaluate.py --help`.

<details>
<summary>Evaluate MMMU using a normalized manifest</summary>

Prepare a manifest using the [documented schema](docs/evaluation.md#normalized-manifests), then run:

```bash
python scripts/evaluate.py \
  --model-path "$MODEL_PATH" \
  --dataset MMMU \
  --manifest /path/to/mmmu_manifest.jsonl \
  --budget 64 \
  --device cuda:0 \
  --output-dir outputs/mmmu_b64
```

</details>

Each run saves `summary.json`, `per_sample.csv`, and `run_config.json`, plus `image_cache/` when required. MM-Vet requires an external judge for official evaluation; official benchmark scripts remain authoritative.

## 🧪 Reproducibility <a id="reproducibility"></a>

Run the allocator regression checks without model weights, benchmark data, or CUDA:

```bash
python -m unittest discover -s tests -v
```

The [released configuration](configs/qwen2_5_vl_7b.json) records image size, token budgets, precision, and seed. Each evaluation saves its runtime parameters in `run_config.json`.

## 🗂️ Documentation <a id="documentation"></a>

| Resource | Contents |
| :--- | :--- |
| [Method guide](docs/method.md) | Allocation, local selection, pruning guarantees, and source map |
| [Evaluation guide](docs/evaluation.md) | Datasets, manifests, commands, outputs, and scoring |
| [Released configuration](configs/qwen2_5_vl_7b.json) | Model and token-budget settings |

<details>
<summary>Repository structure <a id="project-structure"></a></summary>

```text
S2Prune/
├── assets/           Paper figures and wordmark
├── configs/          Released model and token-budget settings
├── docs/             Method and evaluation guides
├── s2prune/          Allocation, selection, pruning, and data adapters
├── scripts/          Single-image checks and benchmark evaluation
├── tests/            Allocator regression checks
└── CITATION.cff      Machine-readable citation metadata
```

</details>

## 🔖 Citation <a id="citation"></a>

If you find S²Prune useful for your research, please cite our paper:

```bibtex
@misc{jia2026s2prune,
  title = {S$^2$Prune: Spatially Structured Visual Token Pruning
           for Multimodal Large Language Models},
  author = {Yuanyuan Jia and Shunpu Tang and Qianqian Yang},
  year = {2026},
  eprint = {2609.01224},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2609.01224}
}
```

Citation-manager metadata is available in [CITATION.cff](CITATION.cff).

## 🏅 Acknowledgements

We thank the [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) and [Hugging Face Transformers](https://github.com/huggingface/transformers) teams for their open-source contributions.

# InVisible: Unified Benchmark & XAI Forensic Diagnostics Framework

> **Academic Thesis Project** — A unified, headless-ready framework for backdoor attack evaluation, forensic auditing, and Explainable AI (XAI) diagnostics in Deep Neural Networks.

---

## Overview

**InVisible** is a modular benchmarking and forensic diagnostics framework developed as part of a university thesis. It provides an end-to-end pipeline to evaluate backdoor vulnerabilities, trigger stealthiness, and defense evasion across computer vision models and datasets (such as **CIFAR-10** and **GTSRB**).

The framework supports both interactive experimentation via **Jupyter Notebooks** and automated, reproducible **CLI execution** on headless servers or HPC clusters.

---

## Key Features & Operating Modes

InVisible implements **5 selectable operating modes** covering the full spectrum of backdoor auditing and evaluation:

1. **`DATASET_ONLY`** — *Model-Free Dataset Forensics*
   - Evaluates dataset integrity without requiring a trained model.
   - Performs frozen ImageNet feature extraction alongside bivariate and spectral clustering to detect poisoned samples.

2. **`MODEL_ONLY`** — *Data-Free Model Inspection*
   - Evaluates neural network weights without access to training or test data.
   - Includes UCLC Lipschitz analysis, Activation Maximization (AM) prototypes, Zhu & Cangelosi (2025) metrics, and Equiangular Tight Frame (ETF) Neural Collapse diagnostics.

3. **`BLIND_AUDIT`** — *Joint Blind Model + Dataset Audit*
   - Performs a blind audit of both model and dataset without prior knowledge of whether—or which—samples or classes are compromised.
   - Integrates state-of-the-art detection and attribution methods: **Neural Cleanse (MAD)**, **ABS**, **TABOR**, **Activation Clustering (AC)**, **Spectral Signatures**, **SentiNet**, **BYE**, and **Captum** XAI attributions.

4. **`ATTACKER_IMAGE_LEVEL`** — *Trigger Stealthiness & Perceptual Distortion*
   - Verifies trigger imperceptibility and spectral/perceptual distortion on clean vs. triggered image pairs.
   - Computes **SSIM**, **PSNR**, **LPIPS**, $L_0 / L_2 / L_\infty$ norms, and **2D FFT** spectral analysis.

5. **`ATTACKER_MODEL_LEVEL`** — *Post-Training White-Box Attacker Evaluation*
   - Comprehensive post-training evaluation of backdoor effectiveness and XAI consistency.
   - Measures **Attack Success Rate (ASR)**, **Clean Data Accuracy (CDA)**, accuracy drop, **Grad-CAM**, **RISE**, **TAC**, **FCT**, inference latency, and defense evasion.

---

## Repository Structure

```text
InVisible/
├── Notebook And Sync/
│   ├── InVisible.ipynb        # Core interactive notebook containing the full framework
│   ├── MainNotebook.ipynb     # Main orchestration notebook
│   ├── sync_framework.py      # Automated 2-phase converter (.ipynb -> standalone .py CLI)
│   └── Attacks/               # Attack definitions and configurations
├── Script/
│   ├── InVisible.py           # Standalone, headless-ready CLI script (auto-generated)
│   └── requirements.txt       # Python dependencies
└── Output/
    ├── cifar10.xlsx           # Benchmark results for CIFAR-10
    └── gtsrb.xlsx             # Benchmark results for GTSRB
```

---

## Installation

### Prerequisites
- Python **3.9+**
- CUDA-capable GPU recommended (supports PyTorch `expandable_segments:True` for memory-efficient execution)

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/ZulloFrancesco/InVisible.git
   cd InVisible
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux / macOS
   source venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r Script/requirements.txt
   ```

---

## Usage

### 1. Standalone CLI Execution (Headless / Server)

Run `Script/InVisible.py` directly from the terminal using the 5 centralized CLI parameters:

```bash
python Script/InVisible.py \
  --mode blind_audit \
  --arch resnet18 \
  --training_resolution 224x224 \
  --dataset_path /path/to/dataset \
  --model_path /path/to/model.pth
```

#### CLI Arguments

| Argument | Description | Default |
| :--- | :--- | :--- |
| `--mode` | Operating mode (`dataset_only`, `model_only`, `blind_audit`, `attacker_image_level`, `attacker_model_level`) | `blind_audit` |
| `--arch` | Target neural network architecture (e.g., `resnet18`, `resnet50`, etc.) | `resnet18` |
| `--training_resolution` | Input image resolution (e.g., `32x32`, `64x64`, `224x224`) | `224x224` |
| `--dataset_path` | Path to the target dataset | `None` |
| `--model_path` | Path to the pre-trained model weights | `None` |

### 2. Interactive Notebook & Sync Workflow

If you modify `Notebook And Sync/InVisible.ipynb`, you can automatically regenerate the standalone CLI script using `sync_framework.py`:

```bash
cd "Notebook And Sync"
python sync_framework.py
```

`sync_framework.py` performs a two-phase conversion:
- **Phase 1 (BUILD):** Injects CLI `argparse` configuration, headless `matplotlib` (`Agg` backend), and sanitizes hardcoded paths.
- **Phase 2 (CONVERT):** Exports the notebook to a clean, executable `.py` script.

---

## Dependencies

Core libraries used in this project (see [`Script/requirements.txt`](Script/requirements.txt) for exact version constraints):
- **Deep Learning:** `torch`, `torchvision`, `torchsummary`, `torchview`
- **XAI & Perceptual Metrics:** `captum`, `lpips`, `scikit-image`
- **Scientific & Data:** `numpy`, `scipy`, `scikit-learn`, `pandas`, `opencv-python`, `Pillow`
- **Visualization & Telemetry:** `matplotlib`, `seaborn`, `tensorboard`, `tqdm`, `psutil`

---

## Results

Pre-computed benchmark outputs and forensic evaluation metrics for **CIFAR-10** and **GTSRB** are available in the `Output/` directory:
- [`Output/cifar10.xlsx`](Output/cifar10.xlsx)
- [`Output/gtsrb.xlsx`](Output/gtsrb.xlsx)

---

## License & Academic Context

This software was developed as part of a university thesis project. Please cite or reference the thesis work if you use this framework in academic research.

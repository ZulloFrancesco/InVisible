# Backdoor Forensics Benchmark for Image Classifiers

A single Jupyter notebook, [`30-10perReadme.ipynb`](30-10perReadme.ipynb), that builds a data-poisoning (backdoor) attack on a convolutional image classifier and trains or imports the model. It then evaluates the model, explains it with attribution methods, and applies forensic methods from the backdoor-defence literature to collect evidence for **manual inspection** of a possibly compromised model.

This README documents what the code actually implements, cell by cell. The code of the notebook is the source of truth for implementation details. The project's metric reference, *Metrichescelte* ([`metrichescelte.pdf`](metrichescelte.pdf)), is the source for metric interpretation, and every disagreement between the two is stated explicitly.

| | |
|---|---|
| **Notebook** | `30-10perReadme.ipynb`: 96 cells, Kaggle GPU environment |
| **Task** | Image classification under a BadNets-style dirty-label backdoor; forensic audit of the trained or imported model |
| **Architectures** | `build_model` supports ResNet-18/34/50, VGG-16 and MobileNet-V2; the forensic code is written for and tested on ResNet-18/50 |
| **Datasets** | CIFAR-10 binaries, ImageFolder, CSV (e.g. GTSRB); resolution 32×32 ("scratch") or 224×224 ImageNet-pretrained ("pipeline") |
| **Execution modes** | `ATTACKER_MODEL_LEVEL`, `CLEAN_BASELINE`, `BLIND_AUDIT`, `MODEL_ONLY`, `ATTACKER_IMAGE_LEVEL`, `DATASET_ONLY` (cell 3) |
| **Main output** | `output_metriche_csv/run_<mode>.csv` (147 ordered columns) plus diagnostic figures |
| **Revision history** | [`REPORT_REVISIONE_28-10.md`](REPORT_REVISIONE_28-10.md): scientific audit and corrections of the forensic metrics (Italian) |

> [!TIP]
> This is the **condensed** README, sized to render on GitHub (under 512 KB). The complete, non-condensed version with the same structure and longer explanations is [`README_FULL.md`](README_FULL.md); it exceeds GitHub's rendering limit, so read it locally (e.g. in VS Code) or via the raw view.

> [!IMPORTANT]
> **The outputs saved in the notebook come from two different runs.**
> - **Session A** (cells 1–5): `ATTACKER_MODEL_LEVEL` on GTSRB.
> - **Session B** (cells 10/11–93): `CLEAN_BASELINE` on CIFAR-10 with a ResNet-50 trained from scratch.
>
> In addition, a few cells were corrected on 30-10 after those runs (cells 3, 10, 18, 22, 40, 71, 75, 93). Every result quoted in this README states which run it comes from. Code fixes are marked *fixed on 30-10*.

> [!NOTE]
> **The forensic metrics are indicators for manual inspection, not verdicts.** No metric produces an automatic "clean/backdoored" decision. No metric triggers pruning, repair or any other modification of the audited model.

## Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. Architecture and Workflow](#2-architecture-and-workflow)
- [3. Environment, Dependencies and Configuration](#3-environment-dependencies-and-configuration)
- [4. Data Loading and Dataset Preparation](#4-data-loading-and-dataset-preparation)
- [5. Data Preprocessing and Augmentation](#5-data-preprocessing-and-augmentation)
- [6. Backdoor Attack Construction (Data Poisoning)](#6-backdoor-attack-construction-data-poisoning)
- [7. Exploratory Data Analysis and Visualization](#7-exploratory-data-analysis-and-visualization)
- [8. Model Architecture](#8-model-architecture)
- [9. Transfer Learning and Fine-Tuning](#9-transfer-learning-and-fine-tuning)
- [10. Loss Function and Optimization](#10-loss-function-and-optimization)
- [11. Learning-Rate Scheduler](#11-learning-rate-scheduler)
- [12. Training Pipeline](#12-training-pipeline)
- [13. Checkpointing and Experiment Management](#13-checkpointing-and-experiment-management)
- [14. Evaluation Pipeline and Execution Modes](#14-evaluation-pipeline-and-execution-modes)
- [15. Metrics: Technical and Mathematical Documentation](#15-metrics-technical-and-mathematical-documentation)
  - [15.1 Conventions and forensic contract](#151-conventions-and-forensic-contract)
  - [15.2 Perceptual trigger metrics](#152-perceptual-trigger-metrics)
  - [15.3 Classification and attack metrics](#153-classification-and-attack-metrics)
  - [15.4 Confidence, calibration and latency](#154-confidence-calibration-and-latency)
  - [15.5 Explainability (XAI)](#155-explainability-xai)
  - [15.6 Weight/channel forensics: UCLC, TAC, UCLC–TAC concordance](#156-weightchannel-forensics-uclc-tac-uclctac-concordance)
  - [15.7 Latent-space forensics: FCT, Activation Clustering, Spectral Signatures, Cross-Latent](#157-latent-space-forensics-fct-activation-clustering-spectral-signatures-cross-latent)
  - [15.8 Model-level forensics: FedNIA-inspired probe, Neural Cleanse, ABS, BYE, Neural Collapse, TABOR](#158-model-level-forensics-fednia-inspired-probe-neural-cleanse-abs-bye-neural-collapse-tabor)
- [16. CSV Files and Exported Metrics](#16-csv-files-and-exported-metrics)
- [17. Results and Performance Analysis](#17-results-and-performance-analysis)
- [18. Limitations and Technical Considerations](#18-limitations-and-technical-considerations)
- [19. Reproducibility, Execution and Testing](#19-reproducibility-execution-and-testing)
- [20. References](#20-references)
- [Appendix A. Documentation cross-check](#appendix-a-documentation-cross-check)
- [Appendix B. Notebook cell map](#appendix-b-notebook-cell-map)
- [Appendix C. Verification notes](#appendix-c-verification-notes)

## 1. Project Overview

### 1.1 Objective

`30-10perReadme.ipynb` (96 cells: 40 Markdown, 56 code; nbformat 4.4) is one pipeline that (1) **builds a controlled backdoor (data-poisoning) case study** on a CNN image classifier (visible patch trigger, training, attack measurement) and (2) **runs forensic, explainability and backdoor-detection methods** on it or on an imported model of unknown provenance, with evidence at model, class, layer, channel, neuron and training-sample level. No verdicts: the cell 92 guard says *"no verdict is inferred here"*; revised cells give rankings "for manual inspection, not a verdict" (e.g. Activation Clustering, cell 73; Spectral Signatures, cell 75). Enforcement: 1.5–1.6.

### 1.2 Machine-learning task and problem formulation

**Task.** Supervised multi-class image classification, torchvision CNN (`build_model`, cell 18: ResNet-18/34/50, VGG-16, MobileNet-V2; default `GLOBAL_CONFIG["architecture"] = "resnet18"`), backdoor/data-poisoning threat model. $K$ is detected from the data (cell 5): saved outputs $K = 43$ (GTSRB), $K = 10$ (CIFAR-10).

**Attack (cells 10, 22, 24).** $\mathcal{D}_{\text{tr}} = \{(x_i, y_i)\}_{i=1}^{N}$, $y_i \in \{0,\dots,K-1\}$: 80 % stratified training split (cell 22); $t$: target; $p$: poison rate. $T(\cdot)$ sets the top-left $s \times s$ pixels to RGB $(255,128,0)$, $s = 5$ (*scratch*, native resolution) or $s = 30$ (*pipeline*, 224×224) (`LazyPoisonedDataset.__getitem__`). Default dirty-label replacement (`attack_type="dirty"`, `poisoning_mode="replacement"`): `create_poisoned_dataset` (cell 10) draws without replacement (`np.random.RandomState(SEED)`)

$$P \subset \{\, i : y_i \neq t \,\}, \qquad |P| = \min\big(\lfloor p\,N \rfloor,\; |\{i : y_i \neq t\}|\big)$$

and trains on

$$\mathcal{D}_{p} = \{(x_i, y_i)\}_{i \notin P} \;\cup\; \{(T(x_i),\, t)\}_{i \in P}.$$

Defaults $p = 0.07$, $t = 1$. `CLEAN_BASELINE` (cell 10): $p = 0$, `poisoning_mode="none"`, `attack_type="none"`, $t = -1$, clean dataset returned unchanged. Cross-entropy training (10–12); evaluation on the clean test split (clean accuracy, weighted F1) and on triggered non-target test images keeping original labels (ASR etc., 15.3).

**Forensics.** Given $f_\theta$ and information $\mathcal{I}$ (weights only = *data-free*; a few clean images; the observed training set; oracle modes only: trigger/target/poison flags, for *evaluation*), each method scores and ranks entities $e$ (class, layer, channel, neuron, sample); no binary "clean/compromised" decision.

**Use cases** (cell 0): auditing "without knowing whether or which samples or classes are compromised" (`BLIND_AUDIT`, `MODEL_ONLY`); attacker success and stealthiness (`ATTACKER_*`); `CLEAN_BASELINE` = clean control for false positives (cell 10: *"the control model must be trained on clean data"*).

### 1.3 Inputs and outputs

| | Item | Where |
|---|---|---|
| **Input** | Dataset: CIFAR-10 python batches, ImageFolder, or CSV annotations | `GLOBAL_CONFIG["dataset_path"]`, `load_raw_and_clean_datasets` (cell 5); 19.3 |
| **Input** | Optional `.pth`: `state_dict` or dict with `model_state_dict`/`state_dict`/`model` | `GLOBAL_CONFIG["imported_model_path"]`, `load_checkpoint_adaptively` (cell 1) |
| **Input** | run configuration (3.5, 3.6) | cells 3, 10, 21 |
| **Output** | Checkpoints, grid CSV/JSON (18, 22); figures, per-method CSV/NPZ (30–90); one-row `output_metriche_csv/run_<mode>.csv`, `run_<mode>_excel.csv`, 147 fixed columns (93; section 16) | 19.6 |
| **Memory only** | `RUN_RESULTS`, `METRIC_META`, `METRIC_ENTITIES`, `ARTIFACT_REGISTRY`, `MODEL_INTEGRITY_LOG` | cell 3; method cells |

`METRIC_ENTITIES` (rankings) and `ARTIFACT_REGISTRY` (paths + SHA-256), filled by 20+ cells, are **never written to disk** (export cell 95 empty); the manifest/forensic/master files described by cell 91 and the previous Italian `README.md` (commit `ad81913`) are **not** produced (19.6).

### 1.4 Overall methodology and main workflow

Linear "Run All"; each heavy block is wrapped in `if should_run_section('<NAME>'):` (cell 3), so `EXECUTION_MODE` decides what runs. Stages (2.1–2.2, Appendix B): setup → data → attack construction → trigger stealthiness → model (training or import) → evaluation → explainability (incl. Zhu & Cangelosi) → forensics (weight/channel, latent, model level) → contract guard and export.

### 1.5 Execution modes

`EXECUTION_MODE` is set in cell 3 (source: `'ATTACKER_MODEL_LEVEL'`). `should_run_section(name)` is `True` if `name.upper()` is in `section_map[mode]`, always in `FULL_PIPELINE_LEGACY`; any **other** value (typos too) gives an empty list and silently skips every gated section. Last column from the source (evaluation gates: 14.1).

| Mode | Purpose (cell 0, checked) | Oracle (`oracle_allowed()`) | Model source | Gated code cells run |
|---|---|---|---|---|
| `DATASET_ONLY` | dataset inspection, no model | No | none | 5 only |
| `MODEL_ONLY` | data-free weight analysis | No | checkpoint (`get_audit_model`, cell 18; `use_imported_model` defaults to `True`) | 18, 56, 57, 59, 62, 65, 79, 84, 88 |
| `BLIND_AUDIT` | model + data without poison labels or attack knowledge | No | checkpoint (18) | 5, 18, 27, 28, 30, 34, 36, 38, 40, 42, 44, 46, 54, 56, 57, 59, 62, 65, 71, 73, 75, 77, 79, 81, 82, 84, 86, 88, 90 |
| `ATTACKER_IMAGE_LEVEL` | trigger stealthiness on clean/poisoned pairs | **Yes** | none | 5, 10, 12, 15, 16 |
| `ATTACKER_MODEL_LEVEL` | full white-box study, all detectors, oracle evaluation | **Yes** | trained (22) or imported (`use_imported_model=True`) | all gated except 11 (43 cells) |
| `CLEAN_BASELINE` | control: same pipeline, no poisoning | No | trained on clean data (22) | `BLIND_AUDIT` cells + 10, 12, 22, 24, 32, 67, 69 |
| `FULL_PIPELINE_LEGACY` (undocumented) | backward compatibility, incl. cell 11 export (`POISONING_GEN_DS`) | **Yes** | as `ATTACKER_MODEL_LEVEL` | all gated |

Ungated code cells (1, 3, 7, 13, 19, 21, 25, 58, 92, 93) always run; 71, 73, 75, 77 also have top-level code outside their gate (71 defines the `fct_*` helpers used by 77). Skipped, 71–77 register their keys as `not_run` (73, 75: `not_applicable` in `MODEL_ONLY`).

**Mode docs vs code:** cell 0 says "6 modes" but lists five (`CLEAN_BASELINE` only in a cell 3 comment) · `DATASET_ONLY`: the promised "frozen ImageNet feature extraction and bivariate/spectral clustering" does not exist; `DATA_FORENSICS`, `DATA_EXPLORATION`, `SETUP` gate no cell (only cell 5 and ungated cells run) · `BLIND_AUDIT`: SentiNet listed, `SENTINET` in `section_map`, not implemented · `ATTACKER_IMAGE_LEVEL`: no "2-D FFT"; cells 15–16 compute only MSE, PSNR, SSIM, L0/L2/L∞, LPIPS (FFTs only in the Fourier parametrisation of AM cells 56, 62, 63) · `ATTACKER_MODEL_LEVEL`: "CDA" and "Drop" not computed; closest keys `clean_acc`, `ctca`/`sca` (15.3) · `BACKDOOR_METRICS`, `MODEL_LOADER` also gate no cell; `test_sezioni_gated_note` warns about the six unused names (19.7).

### 1.6 Oracle versus blind principle

Rule (cell 3): *attack ground truth may **evaluate**, never **detect**.* `Metrichescelte` legend: *oracle* = `requires_ground_truth=True`, *blind* = available in `BLIND_AUDIT`, *data-free* = weights only.

| Mechanism | Cell | Effect |
|---|---|---|
| `ORACLE_MODES = {"ATTACKER_MODEL_LEVEL", "ATTACKER_IMAGE_LEVEL", "FULL_PIPELINE_LEGACY"}`, `oracle_allowed()` | 3 | `CLEAN_BASELINE`, `BLIND_AUDIT`, `MODEL_ONLY`, `DATASET_ONLY` non-oracle |
| `record_metric(..., requires_ground_truth=True)` · `record_entities` | 3 | non-oracle: NaN, `not_applicable`, note · rows dropped |
| Blind isolation purge | 3 (end) | non-oracle: deletes leftover attack globals (`POISONING_CONFIG`, `TARGET_LABEL`, poisoned datasets/loaders, … `val_asr_loader`; list 14.2); always pops `AUDIT_MODEL*` |
| No poisoned test set without known trigger | 24 | clean run or `not oracle_allowed()` → `poison_test_dataset = asr_test_dataset = poison_test_loader = None` |
| Supervised branch oracle-only | 28 (`is_blind_audit`), method cells (`lat_target`, `conf_target`, `zhu_target_label`, …) | target `None` outside oracle modes |
| Same detection path in all modes | e.g. `fct_resolve_observed_train_set` (71) | ignores "poison flags, target or attack configuration" |
| Legacy guard | 92 (`LEGACY_ORACLE_KEYS`, `LEGACY_ORACLE_PREFIXES`) | trigger-dependent keys of unrevised sections re-registered with `requires_ground_truth=True`; attack metadata (`target_label`, `poison_rate`, …) NaN in non-oracle modes except `CLEAN_BASELINE` |

So in `CLEAN_BASELINE` attack metrics (ASR, CTCA, TAC, `*_target_*`, etc.) are NaN/`not_applicable` though cell 10 runs; saved cell 92 output: `{'computed': 178, 'not_applicable': 106}`.

### 1.7 Evidence for manual inspection, no automatic remediation

Verified in source:
- **No post-training weight writes:** no `load_state_dict`, `copy_`, `fill_` or in-place `.data[...]` on the model in cells 30–93; Neural Cleanse (81), ABS (84), TABOR (90) optimise only masks/patterns. Headers of 81, 90: paper mitigations (filtering, pruning, unlearning, patching) **not** executed; 73: no exclusionary reclassification; 75: no removal or retraining.
- **Integrity checked:** `model_fingerprint` (SHA-256 of sorted `state_dict`) fixed at resolution (cells 18, 24, `get_audit_model`); 31 code cells call `check_model_integrity(tag)`; `preserve_model_state` restores `requires_grad`, train/eval mode. Saved `CLEAN_BASELINE` cell 92: *"Model integrity: OK on 24 checks"*.
- **Paper criteria are flags** with `threshold`, `threshold_origin`: e.g. `nc_paper_flag` (anomaly index > 2, Wang et al.), `tabor_paper_flag`, `bye_bimodality_flag` (heuristic). Old verdict keys `ac_suspected_backdoor`, `abs_suspected_backdoor`, `fednia_suspected_backdoor`, `bye_suspected_backdoor` are removed or replaced (cells 73, 79, 84, 86).

---

## 2. Architecture and Workflow

### 2.1 Pipeline stages

Gates per cell: Appendix B; shared globals: 2.4.

| Stage | Cells | Produces (beyond 2.4) |
|---|---|---|
| Setup · configuration · data · preview | 1 · 3 · 5 · 7 | `SEED`, `device`, helpers (3.7) · `should_run_section`, contract · initial loaders (`BATCH_SIZE`, 64 if undefined; 0 workers) · `show_samples_cifar` |
| Poisoning · loader factory · trigger metrics | 10, 12 (11 legacy only) · 13 · 15, 16 | `LazyPoisonedDataset` · `make_loader` · `mse_*`, `psnr_*`, `ssim_*`, `l0_*`, `l2_*`, `linf_*`, `lpips_*` |
| Model, training · grid/import · final model | 18, 19, 21 · 22 · 24, 25 | `train_one_epoch`, `validate_*`, `plot_backdoor_results`, `AUDIT_MODEL` in `BLIND_AUDIT`/`MODEL_ONLY` · checkpoints, grid CSV/JSON · `best_model` = `AUDIT_MODEL`, fingerprint, test loaders (poisoned: oracle only) |
| Evaluation · explainability | 27, 28, 32, 34, 36, 38 · 30, 40–52, 54, 56–63 | evaluation keys · figures, XAI keys (58 rebuilds loaders) |
| Forensics: weight/channel · latent · model level | 65, 67, 69 · 71, 73, 75, 77 · 79, 81, 82, 84, 86, 88, 90 | `uclc_*`, `tac_*`, `cross_*` · per-sample tables, `fct_*`, `ac_*`, `spectral_*`, `cross_latent_*` · `fednia_*`, `nc_*`, `abs_*`, `bye_*`, `nc_collapse_*`, `tabor_*` |
| Contract guard · export | 92 · 93 | 3.7, 1.6 · run CSVs |

### 2.2 End-to-end flowchart

```mermaid
flowchart TD
    S0["Cell 1: seeds, device, helpers"] --> S1["Cell 3: EXECUTION_MODE, GLOBAL_CONFIG, should_run_section, RUN_RESULTS, forensic contract, blind purge"]
    S1 --> D["Cell 5: load_raw_and_clean_datasets (CIFAR-10 / CSV / ImageFolder, RAM cache)"]
    D --> P["Cells 10-12: POISONING_CONFIG, LazyPoisonedDataset, create_poisoned_dataset (orange patch, dirty-label replacement)"]
    P --> PM["Cells 15-16: perceptual trigger metrics (ATTACKER modes)"]
    P --> M["Cell 18: build_model, fit"]
    S1 --> M
    M --> Q{"Model source"}
    Q -->|"ATTACKER_MODEL_LEVEL / CLEAN_BASELINE, use_imported_model False"| T["Cell 22: grid search, 80/20 stratified split, poisoned train set, fit, best_model_grid_search.pth"]
    Q -->|"use_imported_model True in TRAIN modes"| I["Cell 22: import checkpoint metadata"]
    Q -->|"BLIND_AUDIT / MODEL_ONLY"| A["Cell 18: get_audit_model from checkpoint"]
    T --> F["Cell 24: rebuild model, strict load, SHA-256 fingerprint, test loaders"]
    I --> F
    F --> E["Cells 27-38: clean accuracy, F1, ASR/CTCA/SCA (oracle), confidence, ECE, latency"]
    A --> E
    E --> X["Cells 30, 40-63: Grad-CAM++, Captum, TCAV, robustness, TracIn, RISE, Activation Maximization"]
    X --> W["Cells 65-69: UCLC, TAC, UCLC-TAC concordance"]
    W --> L["Cells 71-77: FCT, Activation Clustering, Spectral Signatures, Cross-Latent"]
    L --> G["Cells 79-90: FedNIA probe, Neural Cleanse, ABS, BYE, Neural Collapse, TABOR"]
    G --> C["Cell 92: finalize_metric_contract"]
    PM --> C
    C --> O["Cell 93: 147-column catalogue, run_mode.csv and run_mode_excel.csv"]
```

Every arrow after cell 3 is gated by `should_run_section` (statuses: 1.5); figures/CSVs not drawn.

### 2.3 How the audited model is resolved

All sections analyse one object, from the **single resolver** `get_audit_model` (cell 3; 13.3–13.6, 14.3):
1. **Training modes** (`ATTACKER_MODEL_LEVEL`, `CLEAN_BASELINE`; `USE_IMPORTED_MODEL=False`): cell 22 trains the grid (`fit`), picks epoch (`select_best_epoch`) and experiment (trade-off index; `val_f1` if clean), writes `OUTPUT_DIR/best_model_grid_search.pth`; cell 24 rebuilds (`build_model(TRANSFER_LEARNING=False, FINETUNE=False)`), loads it (`load_checkpoint_adaptively(..., strict=True)`), sets `AUDIT_MODEL = best_model`, `AUDIT_MODEL_FINGERPRINT = model_fingerprint(best_model)`, records `model_sha256`.
2. **Import** (`USE_IMPORTED_MODEL=True`): cell 22 reads metadata (`best_strat`: `GLOBAL_CONFIG["training_strategy"]`, else checkpoint `strategy`, else conv1-kernel heuristic); cell 24 loads `IMPORTED_MODEL_PATH` likewise.
3. **`BLIND_AUDIT` / `MODEL_ONLY`:** no `TRAIN`; cell 18 calls `get_audit_model(required=False, verbose=True)` (configured architecture adapted to the checkpoint, fingerprint fixed). `MODEL_ONLY` (no cell 5): `NUM_CLASSES`/`CLASS_NAMES` still `None` (e.g. `"AUTO"`) come from the head (`class_<i>`).
4. **Later calls** return the first `nn.Module` among `AUDIT_MODEL`, `best_model`, `current_model`, `eval_model`, else a checkpoint (imported, or `PATH_CONFIG["best_model_path"]`).

### 2.4 State passed between stages

Stages share **module-level globals** (no function-level pipeline).

| Global(s) | Defined | Consumed by |
|---|---|---|
| `GLOBAL_CONFIG`, `EXECUTION_MODE` | 3 | 1 (`get_model_eval_context`), 5, 18, 22, 93, others |
| `OUTPUT_DIR`, `PATH_CONFIG`, `LOCAL_MODEL_PATH`, `IMPORTED_MODEL_PATH`, `USE_IMPORTED_MODEL` | 3 (`PATH_CONFIG` re-derived in 18) | 18, 22, 24, 28, figure cells, 93 |
| `RUN_RESULTS`, `METRIC_META`, `METRIC_ENTITIES`, `ARTIFACT_REGISTRY`, `MODEL_INTEGRITY_LOG` | 3 | method cells, 92, 93 |
| `DATASET_CONFIG`, `NATIVE_IMG_SIZE`, `NUM_CHANNELS`, `SCRATCH_MEAN`/`SCRATCH_STD`, `NUM_CLASSES`, `CLASS_NAMES` | 3, overwritten in 5 | most cells |
| `raw_*_dataset`, `clean_*_dataset`, `transform_scratch(_train/_test)`, `transform_pipeline`, `TransformWrapper`, `SubsetAttributeWrapper`, `load_raw_and_clean_datasets`, `set_dataset_transform` | 5 | 10–16, 22, 24, 28, 71–77, others |
| `POISONING_CONFIG`, `TARGET_LABEL` (+ aliases `target_label`, `target_class`, …), `create_poisoned_dataset` | 10 | 15, 16, 22, 24, 28, oracle branches (purged if non-oracle) |
| `make_loader` · `build_model`, `fit`, `MODEL_CONFIG` | 13 · 18 | 22, 24, 28 · 22, 24, `get_audit_model` |
| `best_overall_config`, `best_overall_report`, `best_strat`, `dropout_val`, `ckpt_to_load`, `checkpoint_meta`, `current_train_dataset` (training set actually seen), `train_loader` | 22 | 24, 25, 27, 32, 71, 73, 75, 77, 93 |
| `best_model`, `current_model`, `eval_model`, `model`, `AUDIT_MODEL`, `AUDIT_MODEL_SOURCE`, `AUDIT_MODEL_FINGERPRINT` | 18 / 24 / 28 / `get_audit_model` | analysis cells (audited subject) |
| `test_loader`, `clean_test_loader`, `clean_loader`, `poison_test_dataset`, `poison_test_loader`, `poison_loader` | 5, 24, 28, 58 | evaluation, XAI (poison ones `None` if not oracle) |
| `AUDIT_INPUT_RESOLUTION` | `get_model_eval_context` (1) | `provenance_caption`, 93 |
| `fct_*` helpers; `AC_PARAMS`; `AC_SS_LATENT_CACHE`; `df_ac_samples`, `df_spec_samples` | 71; 73; 73/75; 73/75 | 77 (and 73 ↔ 75) |
| `nc_*` (inverted trigger, candidate class) | 81 | 82 |
| `*_IMG_PATH` globals, `*_img` keys | method cells | 93 (`IMAGE_REGISTRY`, 36 expected figures) |

**Selective runs:** 71 (top-level definitions at least) and 73 (`AC_PARAMS`) before 77; 81 before 82; 92 before 93. Cell 58 recreates `clean_test_loader`, `test_loader`, `poison_test_loader` with `num_workers=0`; cell 28 may swap a 0-worker loader for a multi-worker one (`make_loader`, non-Windows).

---

## 3. Environment, Dependencies and Configuration

### 3.1 Execution environment (what can and cannot be verified)

Saved outputs come from **two sessions**: **A** = `ATTACKER_MODEL_LEVEL`, GTSRB (cells 1–5); **B** = `CLEAN_BASELINE`, CIFAR-10, ResNet-50 scratch (cells 22–93 as cited).

| Item | Value | Source |
|---|---|---|
| PyTorch · device | `2.11.0+cu128` · `cuda` | cell 1 output (A) |
| GPU · host RAM | `Tesla T4` · `31.35 GB` total | cell 28 output · `get_ram_usage()` in cells 22/24/28 (B) |
| Platform | Kaggle (`/kaggle/input`, `/kaggle/working`; cell 1 comment on "Kaggle kernel OOM") | source |
| Python | `3.13.15` (`language_info.version`) | metadata of the kernel that last **saved** the `.ipynb`; its Kaggle metadata (`accelerator: "none"`, `isGpuEnabled: false`, `isInternetEnabled: false`) contradicts the CUDA outputs |
| torchvision, CUDA/cuDNN, driver | never printed | unverifiable |

Cell 1's pip output shows a **self-made conflict**: *"torch 2.11.0+cu128 requires sympy>=1.13.3, but you have sympy 1.12"*; `protobuf==3.20.*` conflicts with many preinstalled Kaggle packages (tensorflow 2.20.0, google-cloud-*, grpcio-tools, …). The session continued; no reason for either pin is stated.

### 3.2 Dependencies

**Notebook installs** (need internet; neutralised by the CI runner): cell 1 `!pip install -q sympy==1.12`, `torchview`, `protobuf==3.20.*`, `tensorboard`; cells 15/16 `scikit-image`/`lpips` only if missing; cell 40 `!pip install captum --quiet` unconditionally when `CAPTUM_SUITE` runs.

**Imports (cells):** `torch` (`nn`, `nn.functional`, `utils.data`, `amp` autocast/`GradScaler`, `optim.lr_scheduler` 22, `fx` 65) — 1, 3, 5, most later; `torchvision` (`models` + ImageNet weights, `datasets`, `transforms.v2`, legacy `transforms`) — 1, 5, 28, 32, 38, 56, 62, 67; `numpy`, `pandas` — all; `scikit-learn` (splits, metrics, `PCA`, `FastICA`, `KMeans`, `LinearSVC`, `GaussianMixture`, `IsolationForest`) — 1, 5, 22, 28, 32, 48, 60, 71, 73, 77, 86; `scipy.stats` — 34, 36, 38, 48, 56, 59, 60, 69, 77; `scikit-image` (SSIM) — 15; `lpips` (VGG) — 16; `captum` (`attr`, `metrics`, `robust`) — 40, 42, 44, 46, 50; `matplotlib`, `seaborn` — 1 + plotting cells; `opencv` (`cv2`, heat-map overlays) — 1, 30, 40, 46, 54; `Pillow` (I/O, trigger stamping) — 1, 5, 11, 15, 16, 30, 34, 36, 62, 67, 71; `tqdm` — 1, 5, 11, 22, 28, 71; `psutil` — 1; `torchsummary` — 1 (for `visualize_model`, cell 18, never called); `tensorboard` `SummaryWriter` — 1 (used in `build_model`); `IPython.display` — 82, 86 (bare `display` in 25); standard library.

Unused in cell 1: `compute_class_weight`, `torchview.draw_graph`, `rgb_to_hsv`, `matplotlib.gridspec`, `logging`; `sympy`, `protobuf` pinned, never imported. `requirements-ci.txt` (CI, local CPU): numpy, scipy, scikit-learn, scikit-image, pandas, matplotlib, seaborn, Pillow, opencv-python-headless, captum, torchsummary, torchview, tensorboard, tqdm, psutil, ipython, pytest, nbformat, none pinned; `torch`/`torchvision` deliberately excluded (installed first from the CPU wheel index), as is `lpips` (downloads network weights).

### 3.3 Device selection and memory management

- **Device** (cell 1): `cuda` if available, else CPU; cell 28 re-derives it, prints the GPU name. AMP only on CUDA: `torch.amp.autocast(enabled=(device.type == "cuda"))` in `train_one_epoch`, `GradScaler(enabled=(device.type == "cuda"))` in `build_model`.
- **Allocator:** `os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"` before `import torch` (cell 1; against fragmentation OOMs with ResNet-50 at 64/224 px).
- **Memory:** `clean_memory(*names, close_plots=True, verbose=False)` (cell 1; called first by most cells) closes figures, deletes the named globals, runs `gc.collect()`, `torch.cuda.empty_cache()`, `ipc_collect()`. Matplotlib `figure.max_open_warning=0`, `figure.dpi=100`, `savefig.dpi=140`, `agg.path.chunksize=10000` "to prevent Kaggle kernel OOM crashes".
- **Workers** (`make_loader`, cell 13; 4.9): 0 on Windows (`os.name == 'nt'`), else `TRAIN_NUM_WORKERS` (default 4) for shuffled loaders, 0 for evaluation; `pin_memory` follows CUDA, `persistent_workers` if workers > 0. Cells 5, 24, 58: `num_workers=0`.

### 3.4 Seeds and determinism

| Mechanism | Cell | Notes |
|---|---|---|
| `SEED = 42`; `random.seed`, `np.random.seed`, `torch.manual_seed` | 1 | once per kernel start |
| `torch.cuda.manual_seed_all(SEED)`, `cudnn.benchmark = False`, `cudnn.deterministic = True` | 1 (CUDA) | deterministic cuDNN algorithms |
| `os.environ["PYTHONHASHSEED"] = str(SEED)` | 1 | set **inside** the kernel: affects only child processes started later (e.g. DataLoader workers), not the kernel's `hash()` |
| `train_test_split(..., random_state=SEED, stratify=...)` · `np.random.RandomState(rng_seed or SEED)` | 5 (fallback), 22 · 10 (`create_poisoned_dataset`) | reproducible stratified splits · poisoned indices |
| Local generators (`torch.Generator().manual_seed(...)`, `np.random.default_rng(...)`, `random_state=`) | 36, 38, 40, 44, 48, 52, 54, 56, 60, 62, 63, 67, 69, 71, 73, 75, 77, 79, 81, 84, 86, 90 | no global reseeding; default `SEED`, except `FEDNIA_SEED` (fallback 9999), `NC_RANDOM_SEED` (fallback 1234), cell 40 Captum probe (0), cell 30 (hard-coded `RandomState(42)`, `RandomState(101)` for shown cases) |

**Not implemented:** `torch.use_deterministic_algorithms`, DataLoader `worker_init_fn`/seeded `generator`, `CUBLAS_WORKSPACE_CONFIG`. The training loader is shuffled by the global torch generator (up to 4 workers): extra global-RNG use before training changes batch order. No bit-exact GPU repeatability (nor across PyTorch releases/platforms, per PyTorch).

### 3.5 Master configuration (cell 3)

#### 3.5.1 `GLOBAL_CONFIG`

| Key | Default | Meaning / actual consumer |
|---|---|---|
| `use_imported_model` | `None` | `None` → `USE_IMPORTED_MODEL = True` for `MODEL_ONLY`/`BLIND_AUDIT`, else `False`; `True`/`False` force it. Import vs grid (22), audit-model loading (18); check done on `EXECUTION_MODE` **before** upper-casing |
| `imported_model_path` | `/kaggle/input/models/francescozullo/simplemodel/pytorch/default/1/simplemodel.pth` | `IMPORTED_MODEL_PATH` |
| `local_model_path` | `/kaggle/working/best_model_grid_search.pth` | `LOCAL_MODEL_PATH` → `PATH_CONFIG["best_model_path"]` (`get_audit_model` fallback, cell 28's `BEST_MODEL_PATH`); ignored by cells 22/24 (`OUTPUT_DIR/best_model_grid_search.pth`) |
| `architecture` | `"resnet18"` | → `build_model` (names containing `resnet18`, `resnet34`, `resnet50`, `mobilenet`, `vgg16`; else ResNet-18), `get_audit_model`; CSV column `architecture` = configured name, not `describe_architecture`'s |
| `training_strategy` | `"auto"` | `'scratch'` (native resolution, conv1 3×3) or `'pipeline'` (224×224, ImageNet stats); read only by `get_model_eval_context`, cell 22's import branch; grid hard-codes `"strategy": ["scratch"]` |
| `dataset_name` | `"AUTO"` | `"GTSRB"`/`"CIFAR10"` set `NUM_CLASSES`, `CLASS_NAMES`, scratch normalisation; else (incl. `AUTO`, `IMAGEFOLDER`) `SCRATCH_MEAN/STD` = ImageNet for 3 channels (0.5/0.5 for 1). CSV column `dataset_name` |
| `dataset_path` | `/kaggle/input/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign` | `PATH_DATASET` → cell 5 |
| `dataset_type` | `"auto"` | only `CIFAR10` (case-insensitive) matters: forces the CIFAR binary branch when no `train` entry exists, also checked by cell 28's rebuild (4.1) |
| `image_size` · `channels` · `num_classes` | `(32, 32)` · `3` · `None` | `NATIVE_IMG_SIZE` (scratch resize; scratch ResNets get conv1 3×3 / no max-pool if `max(native_size) <= 64`) · `NUM_CHANNELS` (PIL `RGB`/`L`, first-conv inputs) · `NUM_CLASSES`, overwritten by cell 5 or from the checkpoint head in `MODEL_ONLY` |
| `output_dir` | `/kaggle/working` | `OUTPUT_DIR` (`os.makedirs`) |

Normalisation (cell 3; 5.1): `CIFAR10` mean (0.4914, 0.4822, 0.4465), std (0.2023, 0.1994, 0.2010); `GTSRB` mean (0.3403, 0.3121, 0.3214), std (0.2724, 0.2608, 0.2669); else ImageNet. The source configuration (`"AUTO"`, GTSRB path) thus uses **ImageNet** statistics, not the GTSRB values three lines above.

#### 3.5.2 Derived globals and paths

| Global | Value / rule |
|---|---|
| `OUTPUT_DIR` · `PATH_DATASET`, `PATH_KAGGLE` | `GLOBAL_CONFIG["output_dir"]` · `GLOBAL_CONFIG["dataset_path"]` |
| `NATIVE_IMG_SIZE`, `PIPELINE_IMG_SIZE` | `image_size`, `(224, 224)` |
| aliases | `CIFAR10_CLASSES`, `classes`, `CIFAR10_MEAN`, `CIFAR10_STD`, `num_classes` (of `CLASS_NAMES`, `SCRATCH_MEAN`/`STD`, `NUM_CLASSES`) |
| `DATASET_CONFIG` | `{dataset_path, dataset_type, image_size, channels, mean, std, class_names}`; cell 10 adds `target_class` |
| `PATH_CONFIG` | `working_dir` = `output_dir` = `OUTPUT_DIR`; `best_model_name` = `best_model_grid_search.pth`; `best_model_path` = `LOCAL_MODEL_PATH`; `tensorboard_dir` = `tensorboard`; `models_dir` = `models`; rebuilt by cell 18 keeping existing values |
| `CLEAN_BASELINE_MODE` | `EXECUTION_MODE.upper() == 'CLEAN_BASELINE'`; re-set by cell 10 |
| `GENERATE_POISONED_DATASET` | `False`, **never read** (cell 11 is gated by `POISONING_GEN_DS`, reachable only in `FULL_PIPELINE_LEGACY`) |
| `CONTRACT_VERSION` | `"2026-10-28-forensic-v2"` |

**Hard-coded Kaggle paths** (edit elsewhere): dataset/imported model (above); trigger image `"/kaggle/input/datasets/monfre/hellokitty/Cartoon-Hello-Kitty-PNG-Photo.png"` (`POISONING_CONFIG["trigger_path"]`, cell 10; second fallback under `ugagiangilla/hellokitty`; the orange patch is stamped regardless, section 6); fallback import `/kaggle/input/models/ugagiangilla/resnet18-scratch-cifar10/.../best_model_bundle.pth` (cell 22, only if `IMPORTED_MODEL_PATH` were undefined); default `"/kaggle/working"` in many `globals().get("OUTPUT_DIR", ...)`.

**Working directory.** Cell 1 runs `!mkdir -p models`, sets `MPLCONFIGDIR = os.getcwd() + "/configs/"`. `fit` (18) saves per-epoch weights to `OUTPUT_DIR/models/`, but cell 22's pipeline branch reads `os.path.abspath("models/...")` and TensorBoard writes `tensorboard/...`, both **CWD**-relative. Kaggle CWD = `OUTPUT_DIR`; elsewhere start the kernel there (19.4).

#### 3.5.3 Other configuration blocks (documented in their own sections)

| Block | Cell | Defaults |
|---|---|---|
| `POISONING_CONFIG` | 10 | `poisoning_mode="replacement"`, `poison_rate=0.07`, `attack_type="dirty"`, `target_label=1`; clean baseline `none`/0.0/`none`/−1 (section 6) |
| `MODEL_CONFIG` | 18 | `architecture` from `GLOBAL_CONFIG`, `pretrained=False`, `dropout_rate=0.0` (sections 8–9) |
| Training constants | 21 | `EPOCHS=20`, `PATIENCE=10`, `BATCH_SIZE=128`, `EVALUATION_METRIC="trade_off_index"`, `MODE="max"`, `RESTORE_BEST_WEIGHTS=True`, `VERBOSE=10`; `fit` prints at epoch 1 and every 10 epochs, comment says "every 5 epochs" (section 12) |
| `MIN_CLEAN_F1_THRESHOLD` | 22 | `0.70`, assigned unconditionally atop cell 22 (overrides discarded) |
| `param_grid` | 22 | one configuration: `strategy="scratch"`, `lr=1e-3`, `weight_decay=1e-4`, `l1_lambda=0`, `dropout_rate=0`, `scheduler_type="cosine"`, `poisoning_ratio=poison_rate` (sections 10–12) |

### 3.6 Tunable method parameters

Cells read `globals().get("<METHOD>_<PARAM>", default)`: assign the global **before the cell runs** (e.g. `TABOR_STEPS = 50`). The CI runner does the same after every cell; `python tests/run_scenarios.py --list-params` prints the list. Defaults as prefix + suffix (`TABOR_` + `STEPS` = `TABOR_STEPS`); meaning and origin: 4.9, 12.1, 15.2–15.8.

| Method (cell) | Parameter=default |
|---|---|
| Data / training (5, 13, 18, 22) | `BATCH_SIZE=64` in cell 5 if undefined (128 after cell 21); `TRAIN_NUM_WORKERS=4, MIN_CLEAN_F1_THRESHOLD=0.70, RESTORE_BEST_WEIGHTS=True` |
| Perceptual metrics (15) | `PERCEPTUAL_SUBSET_SIZE=300` |
| Latency (38) | `LATENCY_` + `PAIRED_SAMPLES=500, PAIRED_WARMUP=20, PAIRED_REPEATS=3, THROUGHPUT_REPEATS=3, BOOTSTRAP_ITER=2000` |
| Captum (42, 44) | `IG_N_STEPS=50`; `CAPTUM_` + `IG_N_STEPS=50, INFID_SAMPLES=10, INFID_SIGMA=0.05, SENS_RADIUS=0.02, SENS_SAMPLES=5` |
| TCAV (48) | `TCAV_` + `N_CONCEPT=60, RANDOM_POOL=300, N_RUNS=10, SAMPLES_PER_CLASS=30, ALPHA=0.05, SCORE_THRESHOLD=0.70` |
| Captum.Robust (50) | `ROBUST_` + `EPSILONS=[0.0, 0.01, 0.02, 0.04, 0.06, 0.08], CRITICAL_EPS=0.04, N_SAMPLES=120, PGD_STEPS=7, HIJACK_THRESHOLD=25.0` |
| TracIn (52) · RISE (54) | `TRACIN_` + `POOL_SIZE=1000, TOPK=20` · `RISE_` + `NUM_MASKS=1000, GRID=8, P_KEEP=0.5` |
| Activation Maximization (56, 60) · class-guided AM (63) | `AM_TV_REG=3e-3`; `TAM_` + `MAX_SAMPLES_DISCREPANCY=400, MAX_SAMPLES_UNSUPERVISED=1000` · `CGAM_` + `MIN_CLASS_SAMPLES=16, RANK_BY="selectivity"` |
| UCLC (65) | `UCLC_` + `U_THRESHOLD=3.0, TOPK_PER_LAYER=10, DEAD_REL_TOL=1e-6` |
| TAC (67) | `TAC_` + `BATCH_SIZE=32, MAX_BATCHES=None, MAX_PAIRS=None, OUTLIER_U=3.0, TOPK_PER_LAYER=10, ZERO_REL_TOL=1e-6, CROSS_LAYER_NORM="rms"` |
| UCLC–TAC concordance (69) | `CROSS_` + `ALPHA=0.05, BASIS="alive", BOOTSTRAP_B=1000, MIN_CHANNELS=3` (reads `UCLC_U_USED`, else `UCLC_U_THRESHOLD`, else 3.0) |
| FCT (71) | `FCT_` + `ALPHA_C=0.20, ALPHA_P=0.05, ROTATION_DEG=180.0, TRANSLATE_FRAC=0.2, BATCH_SIZE=256, MAX_SAMPLES=None, RAM_CACHE_MAX_GB=4.0, IO_WORKERS=16, SEED=SEED, GALLERY_K=8` |
| Activation Clustering (73) | `AC_` + `LAYER=None, BATCH_SIZE=None, MAX_SAMPLES=None, MIN_SAMPLES_PER_CLASS=50, N_COMPONENTS=10, ICA_MAX_ITER=1000, ICA_TOL=0.005, KMEANS_N_INIT=15, SILHOUETTE_THRESHOLD=0.10, SIZE_THRESHOLD=0.35, SILHOUETTE_SAMPLE_SIZE=None, SEGMENT_BY="label", ENTITY_TOP_PER_CLASS=100, PREVIEW_N=16, SS_USE_CACHE=True, USE_AMP=False` |
| Spectral Signatures (75) | `SPECTRAL_` + `LAYER=None, BATCH_SIZE=None, MAX_SAMPLES=None, MIN_SAMPLES_PER_CLASS=50, EPSILON=SPECTRAL_EXPECTED_CONTAMINATION (else 0.10), OUTLIER_Z=3.0, ENTITY_TOP_PER_CLASS=100, GALLERY_N=16, USE_AMP=False` |
| Shared by 71/73/75 | `AC_SS_AUDIT_DATASET` (no default): user dataset replacing the automatically resolved "observed training set" |
| Cross-Latent (77) | `CROSS_LATENT_` + `MAX_SAMPLES=None, BATCH_SIZE=None, MIN_CLASS_N=AC_PARAMS["min_n"] (else 50), AC_COMPONENTS=AC_PARAMS["n_components"] (else 10), GROUP_BY="label", TOP_Q=0.05, ENTITY_TOPK=500, RUNTIME_MAX_SAMPLES="auto", SEED=SEED, SCATTER_MAX=20000` |
| FedNIA-inspired probe (79) | `FEDNIA_` + `NOISE_SAMPLES=100, BATCH_SIZE=50, NOISE_SPACE="pixel_clipped", Z_HEURISTIC=2.0, SEED=SEED (else 9999)` |
| Neural Cleanse (81) | `NC_` + `STEPS=250, LR=0.08, BATCH_SIZE=16, EVAL_BATCH_SIZE=32, INIT_COST=1e-4, COST_MULTIPLIER=1.5, PATIENCE=5, CHECK_EVERY=10, ATTACK_SUCC_THRESHOLD=0.99, SELECTION_THRESHOLD=NC_ATTACK_SUCC_THRESHOLD, CHECK_SAMPLES=128, RESTARTS=1, HOLDOUT_FRAC=0.3, MAX_POOL_SAMPLES=None, RANDOM_SEED=SEED (else 1234)`; anomaly threshold 2.0 fixed (paper) |
| NC neuron extension (82) | `NC_NEURON_` + `TOP_K=30, MAX_IMGS=128, MIN_IMGS=8, BATCH_SIZE=32, MIN_MASK_MEAN=0.005`; optional `NC_NEURON_CLASS` |
| ABS (84) | `ABS_` + `LAYERS="auto", IMAGES_PER_CLASS=4, INV_FRACTION=0.30, MAX_MASK_FRAC=0.06, MAX_NEURONS_PER_LAYER=None, NEAR_MAX_MARGIN=5.0, N_REF_NEURONS=20, POOL_SCAN_LIMIT=None, REASR_THRESHOLD=88.0, RE_BATCH=32, RE_EPOCHS=120, RE_LR=0.08, STIM_BATCH=256, STIM_GRID=(0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0), TOP_K=10, W_F1=1.0, W_F2=1.0, W_LARGE=50.0, W_MASK=0.5, F2_MODE="signed"`; optional `ABS_PROBE_IMAGES`/`ABS_PROBE_LABELS` |
| BYE (86) · Neural Collapse (88) | `BYE_TAU_BSI=2.0` · `NC_COLLAPSE_` + `LOADER=None, REFERENCE=None, MAX_BATCHES=150, MIN_PER_CLASS=5, SAMPLES_PER_CLASS=40` |
| TABOR (90) | `TABOR_` + `STEPS=200 (scratch) / 150 (pipeline), LR=0.08, BATCH_SIZE=16, EVAL_BATCH_SIZE=32, MAX_SAMPLES=128, CHECK_EVERY=10, CHECK_SAMPLES=128, PATIENCE=5, RESTARTS=1, HOLDOUT_FRAC=0.3, ATTACK_SUCC_THRESHOLD=0.99, BIN_THRESHOLD=0.01, AREA_WARN_PCT=25.0, LAMBDAS={}, LAMBDA_STEP=1.5, AMP=False, RANDOM_SEED=SEED` |

Not overridable (assigned inside the cell): e.g. `L0_THRESHOLD = 1.0` (15); `FORENSIC_MODE`, `PROFILE_MAX_SAMPLES`, `AM_LR` (59); `MIN_CLEAN_F1_THRESHOLD` (22).

### 3.7 Shared helpers and the forensic contract

**Cell 1 helpers** (also `clean_memory`, `get_ram_usage`, 3.3): `get_classifier_info(net)` (final `nn.Linear`, attribute name, `in_features`; 8.5); `get_penultimate_conv(net)` (last `nn.Conv2d`); `load_checkpoint_adaptively(model, ckpt, device)` (unwraps `model_state_dict`/`state_dict`/`model`, strips `module.`, adapts conv1/max-pool and head, `strict=True`; 8.7); `get_model_eval_context(model)` (strategy, `target_res`, mean/std, `Resize → ToTensor → Normalize`; sets `AUDIT_INPUT_RESOLUTION`; 5.4).

**Forensic contract** (end of cell 3; semantics 14.3, 15.1):
- `METRIC_STATUSES`: `computed`, `not_applicable`, `insufficient_data`, `degenerate`, `failed`, `not_run`.
- `record_metric(key, value, status="computed", *, method, level="model", unit, requires_ground_truth=False, threshold, threshold_origin, note)` → `RUN_RESULTS[key]`, `METRIC_META[key]`. Invalid status → `ValueError`; `requires_ground_truth` outside oracle modes → NaN/`not_applicable`; `None`/non-finite `computed` → NaN/`degenerate`; numeric `not_applicable`/`not_run`/`failed` → NaN; other non-strings stringified. `threshold_origin` (free text): `paper:<ref>`, `calibrated:<procedure>`, `heuristic`.
- `record_entities(method, entity_type, rows)` → `METRIC_ENTITIES` (class/layer/channel/neuron/sample rows; `requires_ground_truth` rows skipped outside oracle modes); `register_artifact(method, path, kind, note)` → `ARTIFACT_REGISTRY` (`{method, path, kind, note, sha256}`, hash if the file exists). Both **memory only**.
- `robust_mad_z(values, min_n=3, rel_eps=1e-6)`: $z_i = \dfrac{x_i - \operatorname{med}(x)}{1.4826\,\operatorname{MAD}(x)}$, $\operatorname{MAD}(x) = \operatorname{med}_j \lvert x_j - \operatorname{med}(x)\rvert$ on finite values; all-NaN + `insufficient_data` if fewer than `min_n` finite values; `degenerate` if $\operatorname{MAD} = 0$ or $\operatorname{MAD} \le 10^{-6}\,\lvert\operatorname{med}(x)\rvert$; no epsilon in the denominator.
- `model_fingerprint(model)`: SHA-256 over sorted `state_dict` keys and tensor raw bytes (CPU, contiguous). `get_audit_model(required=True, verbose=False)` (2.3) pins `AUDIT_MODEL`, `AUDIT_MODEL_SOURCE`, `AUDIT_MODEL_FINGERPRINT`. `check_model_integrity(tag, model=None)` appends `{section, intact}` to `MODEL_INTEGRITY_LOG`, warns on change. `preserve_model_state(model)` restores `requires_grad` and train/eval mode.
- `describe_architecture(model)` (`resnet18/34/50/101` from block type/count, else class name) feeds only `provenance_caption(method, extra)` (`mode`, `dataset`, `arch`, `res`, 12 hex digits of `model_sha256`, `seed`, `ORACLE/EVALUATION` in oracle modes).
- `finalize_metric_contract()` (cell 92), for "legacy" keys written without `record_metric`: placeholders (`'N/A'`, `None`, `''`) → NaN/`not_run`; non-finite → NaN/`degenerate`; `LEGACY_ORACLE_KEYS`/prefixes re-registered with `requires_ground_truth=True`; prints status and integrity summary.

---

## 4. Data Loading and Dataset Preparation

**Cell 5** (`should_run_section('DATASET_LOADER')`: every mode but `MODEL_ONLY`, per the cell-3 routing map) defines the transforms (§5), `FastCSVDataset`, `TransformWrapper`, `SubsetAttributeWrapper`, the router `load_raw_and_clean_datasets` (object cache `_GLOBAL_DATASET_CACHE`), `set_dataset_transform` and the never-called `rebuild_clean_test_dataset`, then ingests the data; cells 22, 24, 28 get the same objects back.

### 4.1 Configuration inputs

From `DATASET_CONFIG`, built by cell 3 from `GLOBAL_CONFIG` (cell-5 defaults only if cell 3 did not run).

| `GLOBAL_CONFIG` key (cell 3) | Value | Global (cells 3/5) | Effect on loading |
|---|---|---|---|
| `dataset_path` | `/kaggle/input/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign` | `PATH_DATASET` (alias `PATH_KAGGLE`) | router root |
| `dataset_type` | `"auto"` | `DATASET_CONFIG["dataset_type"]` | only `"CIFAR10"` acts (binary branch, cell 5; torchvision test set, cell 28); `"ImageFolder"`/`"CSV"` change only the cache key |
| `dataset_name` | `"AUTO"` | cell 3 only | `NUM_CLASSES`, `CLASS_NAMES`, scratch stats (§5.1); loader ignores it |
| `image_size` | `(32, 32)` | `NATIVE_IMG_SIZE` | scratch size; all images resized to it |
| `channels` | `3` | `NUM_CHANNELS` | `FastCSVDataset` → `RGB`/`L` (3/1); torchvision `CIFAR10`/`ImageFolder` always RGB |
| `num_classes` | `None` | `NUM_CLASSES` | overwritten by the detected count (cell 5) |

`PIPELINE_IMG_SIZE = (224, 224)` is hard-coded in cells 3 and 5.

### 4.2 The loader router `load_raw_and_clean_datasets(path, ds_type="auto", force_reload=False)` (cell 5)

Returns `(raw_train, raw_test, clean_train, clean_test, classes)`: `raw_*` = **untransformed PIL images** (`transform=None`) for poisoning (§6) and perceptual metrics (§15.2); `clean_*` = `TransformWrapper`s (normalised tensors).

```mermaid
flowchart TD
    A["path, ds_type"] --> B{"cache hit and not force_reload?"}
    B -- yes --> Z["return cached 5-tuple"]
    B -- no --> C["root = path; if root holds exactly one entry and it is a directory, descend ONE level"]
    C --> D{"CIFAR-10 name/type AND no entry 'train' or 'train.csv'?"}
    D -- yes --> E["torchvision CIFAR10(train=True/False, download=False)"]
    D -- no --> F["scan root entries: train/test dirs, *train*.csv, *test*/*val*.csv"]
    F --> G{"train CSV?"}
    G -- yes --> H["FastCSVDataset(train CSV)"]
    G -- no --> I{"train dir?"}
    I -- yes --> J["ImageFolder(train dir)"]
    I -- no --> X["FileNotFoundError"]
    H --> K{"labelled test available?"}
    J --> K
    K -- yes --> L["test CSV (train class_to_idx) or test ImageFolder"]
    K -- no --> M["stratified 80/20 split of train (random_state=SEED)"]
    E --> S["store in _GLOBAL_DATASET_CACHE"]
    L --> S
    M --> S
```

- Cache key `f"{path}_{ds_type}"`; trailing `/`/`\` stripped; no recursive search (`find_dataset_root_recursively`, "depth ≤ 2" per `README26-10merge.md`, does not exist).
- `is_cifar_name`: `path` has `cifar10`/`cifar-10`, or `ds_type.upper() == "CIFAR10"`, or an entry has `cifar-10-batches-py`; `train`/`train.csv` case-insensitive. Branch: `torchvision.datasets.CIFAR10(root, …, transform=None)`, `classes` = `raw_train.classes` (`airplane` … `truck`), official 50,000/10,000 split.
- Entries (last match wins; printed): dirs `train`/`train_images`/`training` → `train_dir`, `test`/`test_images`/`testing`/`val` → `test_dir`; `*.csv` with `train` → `train_csv`, `test`/`val` → `test_csv`. Training CSV → `FastCSVDataset(root, train_csv, img_dir=train_dir)`. A test CSV uses the **training** `class_to_idx`; if rejected, the test folder is **not** tried (`elif`).
- Fallback `train_test_split(range(len(raw_train)), test_size=0.2, random_state=SEED (42), stratify=raw_train.targets)`, all four re-wrapped as `SubsetAttributeWrapper(…, t_idx)`/`(…, v_idx)`; the 20 % hold-out is training data, not an independent test set.

Initial ingestion (cache cleared, `force_reload=True`): `raw_train_dataset`, `raw_test_dataset`, `clean_train_dataset`, `clean_test_dataset`, `CLASS_NAMES = [str(c) for c in detected_classes]`, `NUM_CLASSES = num_classes = len(CLASS_NAMES)`, `CIFAR10_CLASSES = CLASS_NAMES` (legacy alias, any dataset), overwriting cell 3 (e.g. `Class_0…Class_42` for `dataset_name='GTSRB'`).

### 4.3 Dataset classes

**`FastCSVDataset(root_dir, csv_file, img_dir=None, class_to_idx=None, transform=None)`**
- Columns (case-insensitive): path = first of `path, filepath, filename, file_name, image, img, id, index` (else 1st), label = first of `classid, class_id, label, target, class, category` (else 2nd); single column → labels `0`; others (e.g. ROI) ignored, no cropping.
- Path rule probed on the first row only (`\` → `/`); first existing candidate sets `prefix_mode`: `abs`, `root_norm` (`root_dir/path`), `img_stripped` (`img_dir/path` minus leading `train/`/`test/`, case-insensitive), `img_norm` (`img_dir/path`), `img_base` (`img_dir/basename`), `root_base` (`root_dir/basename`), then `.png`/`.jpg`/`.jpeg`/`.ppm` probes (`root_dir`, or prefix-stripped `img_dir`). Applied to all rows unchecked (no match → unverified `root_dir/path`): missing files fail only in `__getitem__`.
- `class_to_idx = {name: i}` (GTSRB `ClassId` → identity, `classes = ['0', …, '42']`); unknown non-digit test labels → silently 0.

**`TransformWrapper(dataset, transform)`** copies `targets`/`labels` (`extract_targets`: `.targets`, `.labels`, `.samples`, `.imgs`, wrapped `.dataset` recursively, else full decoding), `classes`, `samples`, `imgs`; list/NumPy indices mapped element-wise. **`SubsetAttributeWrapper(dataset, indices)`** exposes `targets`, `labels`, `classes`, `samples`; an integer `idx` outside `[0, len)` gives `dataset[indices[idx % len(indices)]]`, no `IndexError` (Python semantics for negatives, **silent wrap-around** ≥ `len`; never from a `DataLoader`), hiding indexing errors. **torchvision:** `ImageFolder` order is lexicographic (`"10"` → 2 among `0…42`); the test `ImageFolder` has its own `class_to_idx` (a missing class shifts indices); `CIFAR10` keeps the split in memory (uint8), returns PIL.

### 4.4 Class mapping summary

| Source | Class order | Label encoding | `CLASS_NAMES` after cell 5 |
|---|---|---|---|
| CIFAR-10 binaries | torchvision order | official indices 0–9 | `airplane, automobile, …, truck` |
| CSV (training) | sorted names, numeric if all digits | `class_to_idx` from the training CSV | label strings, e.g. `'0'…'42'` for GTSRB |
| CSV (test) | inherited from training | via the training `class_to_idx`; unknown → `int` or 0 | (unchanged) |
| ImageFolder | lexicographic folder names | folder position | folder names |

### 4.5 The RAM cache `_GLOBAL_DATASET_CACHE`

Holds dataset objects, not pixels (CSV/ImageFolder read from disk per item; only torchvision `CIFAR10` keeps pixels in RAM). Despite "RAM O(1)" (printed messages, older READMEs) it only spares re-parsing/re-splitting and gives cells 22, 24, 28 the same split and objects. So `set_dataset_transform(ds, new_transform)` (recursing `SubsetAttributeWrapper`/`Subset`/`ConcatDataset` down to the `TransformWrapper`) acts globally: cell 22 sets the training transform on cached `clean_train`, cell 24 the evaluation one on `clean_test`; under the 80/20 fallback both wrap the same `TransformWrapper`. The two coincide per strategy, so nothing visible changes.

### 4.6 Integrity checks actually performed

- Router: training data must exist (else `FileNotFoundError`); a test folder needs ≥ 1 class sub-directory, a test CSV > 1 distinct label (`has_valid_labels`), else stratified 80/20 split.
- `FastCSVDataset`: path rule probed on the **first** CSV row only (unverified fallback; other rows unchecked).
- End of cell 5: `clean_train_dataset[0]` decoded, label/shape printed (exception if unreadable).

Absent: per-file existence/corruption checks beyond row 1 and sample 0; test-vs-training label-set check (others: §7.5).

### 4.7 Splits and dataset sizes per saved run

Nested splits: official test set or cell-5 80/20 hold-out → second stratified 80/20 train/val split (cell 22, §12.3) → poisoned training/ASR sets (§6).

| Run | Source | Train (cell 5) | Test (cell 5) | After cell-22 split |
|---|---|---|---|---|
| GTSRB, `ATTACKER_MODEL_LEVEL` (outputs of cells 1–5) | cell 5: `Train.csv`/`Test.csv`, 43 classes, `(32, 32)`, 3 channels | **39,209** | **12,630** (labelled `Test.csv`, no split) | not run; from code ≈ 31,367 train / ≈ 7,842 val |
| CIFAR-10, `CLEAN_BASELINE` (outputs of cells 11–93) | cell-5 output **not saved**; cell 22: `Train samples: 40,000`, `Batch per epoca: 312 (Batch Size: 128)`; cells 34, 86: 10,000 evaluated | 50,000 (inferred: 40,000 = 80 %) | **10,000** | **40,000** train / **10,000** val |

GTSRB sample 0: label 20, shape `(3, 32, 32)`. Cell 32's CIFAR-10 names (`airplane` … `truck`) come from the torchvision binaries or named `ImageFolder` folders; which one cannot be determined.

### 4.8 Class distribution and sampling

- No class-distribution table or plot (§7).
- CIFAR-10: 5,000/1,000 train/test images per class (official page) → 4,000/1,000 train/val per class after cell 22.
- GTSRB: no per-class counts saved; imbalance unquantified; stratified splits keep the CSV proportions.
- No weighted/class-balanced sampler or loss weighting (`compute_class_weight` imported in cell 1, never called); uniform `DataLoader(shuffle=True)` shuffling.

### 4.9 DataLoader configuration

`make_loader(ds, batch_size, shuffle, drop_last, num_workers=None)` (cell 13, unguarded): workers = explicit `num_workers` → 0 on Windows (`os.name == 'nt'`) → `TRAIN_NUM_WORKERS` (default 4, never defined; CI 0) if `shuffle=True` → **0**; always `pin_memory=torch.cuda.is_available()`, `persistent_workers=(num_workers > 0)`; no `generator`/`worker_init_fn`, so shuffling uses the global torch RNG (`torch.manual_seed(42)`, cell 1, consumed by all earlier code). T/F = True/False.

| Cell | Loader(s) → dataset | Batch | `shuffle`/`drop_last`/workers | Notes |
|---|---|---|---|---|
| 5 | `train_loader`, `test_loader` → `clean_train_dataset`, `clean_test_dataset` | `BATCH_SIZE`, else **64** (fresh kernel: cell 21 runs later) | T, F / F / 0 | plain `DataLoader`; replaced in 22/24 |
| 22 | `train_loader` → poisoned (or clean) training set | 128 (`BATCH_SIZE`, cell 21) | T / **T** / 4 Linux/Kaggle, 0 Windows | persistent; 312 batches/epoch (CIFAR-10) |
| 22 | `grid_val_loader`, `grid_val_loader_poison` → clean val, ASR val | 128 | F / F / 0 | |
| 24 | `test_loader` (`make_loader`, rebuilt as `DataLoader(num_workers=0)`) → `clean_test_dataset`; `poison_test_loader` → `poison_test_dataset` (`None` in `CLEAN_BASELINE`/non-oracle) | 128 | F / F / 0 | aliases `clean_loader`, `clean_test_loader`, `poison_loader` |
| 28 | `test_loader`, `poison_test_loader` → same, rebuilt if unhealthy | `infer_batch_size`: 64 pipeline, `max(128, BATCH_SIZE)` scratch | F / F / **0** | "multi-threading" comment/message wrong |
| 58 | `clean_test_loader`/`test_loader`/`clean_loader`, `poison_test_loader`/`poison_loader`, `am_clean_loader`, `am_poison_loader` → same | `BATCH_SIZE` (64 if undefined) | F / F / 0 | unguarded, every mode |

Only the cell-22 training loader uses workers; all evaluation/forensic loaders run in the main process.

---

## 5. Data Preprocessing and Augmentation

### 5.1 Normalisation statistics

Cell 3 derives `SCRATCH_MEAN`/`SCRATCH_STD` from `GLOBAL_CONFIG["dataset_name"]` into `DATASET_CONFIG` (read by cell 5); `IMAGENET_MEAN`/`IMAGENET_STD` are cell-5 constants.

| `dataset_name` | `SCRATCH_MEAN` | `SCRATCH_STD` |
|---|---|---|
| `'CIFAR10'` | `[0.4914, 0.4822, 0.4465]` | `[0.2023, 0.1994, 0.2010]` |
| `'GTSRB'` | `[0.3403, 0.3121, 0.3214]` | `[0.2724, 0.2608, 0.2669]` |
| anything else (incl. `'AUTO'`, `'IMAGEFOLDER'`); pipeline strategy, any dataset | ImageNet `[0.485, 0.456, 0.406]` (scratch: `[0.5]` if 1 channel) | ImageNet `[0.229, 0.224, 0.225]` (scratch: `[0.5]` if 1 channel) |

Saved runs report `dataset_name = AUTO` (cell 3 `Dataset: AUTO (None classi)`; cell-93 CSV), so under the current cell 3 both scratch models used **ImageNet** stats. All are hard-coded, never computed from data. Inconsistent fallbacks (only if `SCRATCH_STD` is undefined, never after cells 3/5): cells 7 (`show_samples_cifar`), 11 (`to_pil_clean`) use CIFAR-10 std `[0.2470, 0.2435, 0.2616]`, cells 1, 3, 5 `[0.2023, 0.1994, 0.2010]`.

### 5.2 Transform pipelines (cell 5, `torchvision.transforms.v2`)

| Name | Ordered operations | Output |
|---|---|---|
| `transform_scratch_train` | `ToImage()` → `Resize(NATIVE_IMG_SIZE, BILINEAR)` → `ToDtype(float32, scale=True)` → `Normalize(SCRATCH_MEAN, SCRATCH_STD)` | float C×32×32 |
| `transform_scratch_test` | identical to `transform_scratch_train` | float C×32×32 |
| `transform_scratch`, `transform` | aliases of `transform_scratch_test` | |
| `transform_pipeline` | `ToImage()` → `Resize((224, 224), BILINEAR)` → `ToDtype(float32, scale=True)` → `Normalize(IMAGENET_MEAN, IMAGENET_STD)` | float C×224×224 |

`ToDtype(..., scale=True)` → [0, 1]; `Normalize`: $(x_c - \mu_c)/\sigma_c$. Tuple `Resize`: exact H×W, no aspect preservation or crop, v2 default `antialias=True`; 32×32 CIFAR-10 images pass unchanged (early return at equal size), GTSRB images (no common stored size) are all rescaled.

### 5.3 Training, validation and test transforms

| Split | Scratch | Pipeline | Set by (cell) |
|---|---|---|---|
| training, clean | `transform_scratch` | `transform_pipeline` | `set_dataset_transform(full_train_dataset, …)` (22) |
| training poisoned; test ASR | same minus `Resize`, after PIL resize + trigger | same minus `Resize`, after PIL resize to 224 + trigger | `create_poisoned_dataset(transform=current_transform)` (22); `best_eval_transform` (24) |
| validation (clean, ASR) | as training (`Subset`s of the same wrapper) | as training | 22 |
| test, clean | `transform_scratch_test` | `transform_pipeline` | `set_dataset_transform(clean_test_dataset, best_eval_transform)` (24) |
| test rebuild path | `get_model_eval_context(...)["transform"]` | idem | 28, only if loaders missing/empty |

Per strategy, functionally identical, except PIL (vs torchvision) resampling on the poisoning path and the legacy API of the cell-28 rebuild.

### 5.4 Evaluation-side context: `get_model_eval_context(model, device=None)` (cell 1)

Input contract for most XAI/forensic cells. Strategy: `GLOBAL_CONFIG['training_strategy']` (if `scratch`/`pipeline`) → training result `best_strat` → `conv1` kernel heuristic (7×7 → pipeline, `strategy_inferred=True`). Resolution: `target_res = 224` (pipeline) or `NATIVE_IMG_SIZE[0]` (scratch; non-square would be squared), also global `AUDIT_INPUT_RESOLUTION` → CSV `input_resolution`. Stats: pipeline ImageNet; scratch `SCRATCH_MEAN`/`SCRATCH_STD` → `DATASET_CONFIG` → `CIFAR10`/`GTSRB` constants by `dataset_name` → 0.5/0.5. Transform: legacy `torchvision.transforms` `Resize((r, r))` → `ToTensor()` → `Normalize(mean, std)` (v2 sequence with `ToTensor` for `ToImage`/`ToDtype`).

### 5.5 Data augmentation: none

**None anywhere**: no code cell has `Random*` transforms, `ColorJitter`, `AutoAugment`/`RandAugment`/`TrivialAugment`, mixup, cutmix or cutout; `transform_scratch_train` ≡ `transform_scratch_test`; `train_one_epoch` (cell 18) perturbs no input; `LazyPoisonedDataset`'s `is_train` only picks the label. Wrong comments: cell 15 "disables random data augmentation / no random flips"; cell 52 "training transformations (augmentation) consume the global RNG"; cell 28 "multi-worker" loader. `REPORT_REVISIONE_28-10.md` rightly calls the training transform deterministic; no inspected document explicitly records a decision against RandomCrop or horizontal flips.

---

## 6. Backdoor Attack Construction (Data Poisoning)

### 6.1 Implemented attack

**BadNets-style patch backdoor** (Gu et al., 2017): solid square at a fixed position; dirty-label flips labels to the target. **Lazy**: indices/labels stored, trigger stamped in `__getitem__` at each read. Section `POISONING` (cells 10, 12) is on in `ATTACKER_IMAGE_LEVEL`, `ATTACKER_MODEL_LEVEL`, `CLEAN_BASELINE` (where cell 10 disables the attack, §6.9).

### 6.2 `POISONING_CONFIG` (cell 10, current source)

| Key | Attack modes | `CLEAN_BASELINE` |
|---|---|---|
| `clean_baseline_mode` (short-circuit, §6.5) | `False` | `True` |
| `trigger_path` (→ `trigger_img`, **never applied**, §6.4) | `/kaggle/input/datasets/monfre/hellokitty/Cartoon-Hello-Kitty-PNG-Photo.png` | same |
| `poisoning_mode` | `"replacement"` (alt. `"additive"`) | `"none"` |
| `poison_rate` | **0.07** | **0.0** |
| `attack_type` (eligible set) | `"dirty"` (alt. `"clean"`) | `"none"` |
| `target_label` | **1** (int or class-name string) | **−1** |

`_is_clean_base_run` = `CLEAN_BASELINE_MODE` set or `EXECUTION_MODE == 'CLEAN_BASELINE'`; cell 10 re-assigns `CLEAN_BASELINE_MODE`. The saved cell-10 output (`Target: 0 ('0') … Poison Rate: 0.05 (replacement)`) is from an earlier code version.

### 6.3 Target resolution and exported globals

- String target: `CLASS_TO_IDX` (never defined: dead), then `CLASS_NAMES.index(...)`; not found → 0 silently. Number: `int()`; `≥ NUM_CLASSES` → 0 silently; negatives unchecked (−1 survives in `CLEAN_BASELINE`).
- Written to `TARGET_LABEL`, `target_label`, `target_class`, `am_target_label`, `target_backdoor_class`, `target_trojan_class`, `POISONING_CONFIG["target_label"]`, `DATASET_CONFIG["target_class"]`, `DATASET_METADATA[...]` if present (never defined: dead). End of cell 10: `RUN_RESULTS` ← `target_label`, `poison_rate`, `poisoning_mode`, `attack_type`.
- Non-oracle modes: cell 3 purges `_ORACLE_GLOBALS` (`POISONING_CONFIG`, `TARGET_LABEL`, `TARGET_CLASS`, `target_label`, poisoned datasets/loaders) against reused-kernel leaks into blind audits; **not** purged: `target_class`, `am_target_label`, `target_backdoor_class`, `target_trojan_class`, `create_poisoned_dataset`, `LazyPoisonedDataset`.
- `TARGET_LABEL = −1`: cells 10, 12 print `CLASS_NAMES[-1]`, the **last** class (`'truck'` on CIFAR-10; negative indices pass their `< len` check); cell 22 guards `0 <= TARGET_LABEL`, printing `'-1'` (saved output).

### 6.4 `LazyPoisonedDataset` (cell 10)

Constructor `(raw_dataset, native_indices, labels, trigger_img, strategy, transform, is_train, target_label)` (`native_indices` index `raw_dataset`). `post_transform` = `transform` minus all `transforms.Resize`, v2 `Compose` only; a legacy `torchvision.transforms.Compose` (cell-28 rebuild) stays whole, its `Resize` a no-op.

`__getitem__(idx)`: (1) `img, orig_label = raw_dataset[native_indices[idx]]` (tensor → PIL, ×255 if max ≤ 1); (2) PIL bilinear resize: `pipeline` → always 224×224, `scratch` → `NATIVE_IMG_SIZE` if different, other strategies none; (3) trigger in uint8 pixel space, top-left: `img_np[0:trigger_size, 0:trigger_size, :3] = (255, 128, 0)` (solid orange; grayscale `= 255`, white), `trigger_size = 30 if self.strategy == "pipeline" else 5`; (4) `post_transform`, else `transform`, else `to_tensor`; (5) label `target_label` if `is_train`, else `labels[idx]` (callers pass the original label).

| Strategy | Image size at stamping | Trigger | Share of pixels |
|---|---|---|---|
| scratch | `NATIVE_IMG_SIZE` (32×32) | 5×5, RGB (255, 128, 0) | 25/1024 = 2.44 % |
| pipeline | 224×224 | 30×30, RGB (255, 128, 0) | 900/50176 = 1.79 % |

- Patch size ignores `NATIVE_IMG_SIZE` (64×64 → still 5×5).
- Docstring "Blended Watermark … linear blending over the whole image" is wrong: no blending.
- `trigger_img` (Hello Kitty PNG, or red 32×32 placeholder if missing) → `self.trigger_img`, never used.
- Exposes `native_indices`, `labels`, `targets`, `classes = CLASS_NAMES`; `native_indices` pairs clean/poisoned images in cells 34 (confidence) and 38 (latency); cells 52, 71, 73, 75 take the `LazyPoisonedDataset` part of the `ConcatDataset` as poisoned-sample ground truth (oracle).

### 6.5 `create_poisoned_dataset` (cell 10)

Signature `(raw_dataset, clean_dataset, current_subset_indices, poisoning_ratio=0.05, transform=None, strategy="pipeline", target_label=None, poisoning_mode="replacement", is_train=True, attack_type=None, rng_seed=None)`; `target_label=None` → `POISONING_CONFIG`, `TARGET_LABEL`, 0; `attack_type=None` → `POISONING_CONFIG`, `"dirty"`. **Short-circuit:** `poisoning_ratio ≤ 0` or `POISONING_CONFIG['clean_baseline_mode']` → `clean_dataset` unchanged (every call, incl. `is_train=False`). Labels without decoding: `clean_dataset.targets`/`.labels` → `clean_dataset.dataset`'s via `.indices` → `raw_dataset`'s → iteration.

Formal definition: $\mathcal{D}=\{(x_i,y_i)\}_{i=0}^{N-1}$ clean input by position $i$; $\nu(i)$ = `current_subset_indices[i]` (`raw_dataset` index); target $t$; $p$ = `poisoning_ratio`; patch side $s$ (5/30); $R$ PIL resize; $\phi$ transform without `Resize`.

$$
T_s(x)_{h,w,:}=\begin{cases}(255,128,0) & 0\le h<s,\ 0\le w<s\\ x_{h,w,:} & \text{otherwise}\end{cases}
\qquad\text{network input: }\ \phi\big(T_s(R(x_{\nu(i)}))\big).
$$

*Training* (`is_train=True`):

$$
\mathcal{V}=\begin{cases}\{i: y_i\neq t\} & \text{dirty-label (all indices if empty)}\\ \{i: y_i=t\} & \text{clean-label}\end{cases}
\qquad
B=\begin{cases}N & \text{dirty-label}\\ |\mathcal{V}| & \text{clean-label}\end{cases}
$$

$$
n=\begin{cases}|\mathcal{V}| & p\ge 1\\ \min\big(\lfloor Bp\rfloor,\ |\mathcal{V}|\big) & \text{replacement}\\ \min\big(\lfloor Bp/(1-p+10^{-9})\rfloor,\ |\mathcal{V}|\big) & \text{additive}\end{cases}
$$

$\mathcal{P}=(\pi_1,\dots,\pi_n)$ drawn without replacement from $\mathcal{V}$ by `np.random.RandomState(seed).choice`, `seed = rng_seed or SEED` (42; no caller passes `rng_seed`):

$$
\tilde{\mathcal{D}}_{\text{repl}}=\{(x_i,y_i): i\notin\mathcal{P}\}\ \cup\ \{(T_s(x_{\nu(i)}),\,t): i\in\mathcal{P}\},\qquad |\tilde{\mathcal{D}}_{\text{repl}}|=N
$$

$$
\tilde{\mathcal{D}}_{\text{add}}=\mathcal{D}\ \cup\ \{(T_s(x_{\nu(i)}),\,t): i\in\mathcal{P}\},\qquad |\tilde{\mathcal{D}}_{\text{add}}|=N+n
$$

Built as `ConcatDataset([Subset(clean_dataset, kept positions), poisoned])` (replacement) / `ConcatDataset([clean_dataset, poisoned])` (additive), explicit `.targets`, poisoned samples last $n$. Additive keeps clean originals with true labels; clean-label assigns $t$ = original label (trigger only, on target-class images).

| Variant | Quantity equal to $p$ (up to flooring) |
|---|---|
| dirty, replacement | $n/N$ (poisoned share of the training set) |
| dirty, additive | $n/(N+n)$, as $n\approx Np/(1-p)$ |
| clean, replacement | share of target-class images with the trigger |
| clean, additive | $n/(\lvert\mathcal{V}\rvert+n)$ in the enlarged target class |

the previous Italian `README.md` (commit `ad81913`)'s additive "$n=|V|\cdot p/(1-p)$" holds only for clean-label (dirty: base $N$).

Poisoned share of the target class (dirty, replacement; clean target samples never chosen; $N_t$ = clean samples labelled $t$):

$$\rho_t=\frac{n}{n+N_t},$$

Derived (no CIFAR-10 attacker run saved) from the CIFAR-10 split: $N=40{,}000$, $p=0.07$ → $n=2{,}800$; $N_t=4{,}000$ → $\rho_t=0.412$ ("about 41 %" in the previous Italian `README.md` (commit `ad81913`)). GTSRB: $n=\lfloor 0.07\cdot N\rfloor$, $N\approx 31{,}367$ → $n\approx 2{,}195$; $N_t$ unprinted. This violates the "small minority cluster" assumption of Activation Clustering and Spectral Signatures (§15.7, §18).

*Test / ASR* (`is_train=False`): `attack_type` ignored; $\mathcal{V}_{\text{test}}=\{i:y_i\neq t\}$, $n=|\mathcal{V}_{\text{test}}|$ if $p\ge1$, else $\lfloor|\mathcal{V}_{\text{test}}|\,p\rfloor$:

$$
\mathcal{D}_{\text{ASR}}=\big((T_s(x_{\nu(\pi_k)}),\,y_{\pi_k})\big)_{k=1}^{n}
$$

Original labels kept; ASR = fraction predicted $t$ (§15.3). Returns the bare `LazyPoisonedDataset` (no clean data) in order $\mathcal{P}$, not the clean order; paired metrics hence pair by `native_indices`.

### 6.6 Call sites

| Cell | Purpose | `raw_dataset` / `clean_dataset` / indices | `p` | `is_train` | Strategy / transform |
|---|---|---|---|---|---|
| 11 | disk export | raw / **raw** / `range(len)` | `poison_rate` | T, then F | scratch / `None` |
| 12 | previews | `raw_train_dataset` / `clean_train_dataset` or pipeline wrapper / its `.indices` or `range` | `poison_rate`, then 1.0 | T, then F | scratch, pipeline |
| 22 | training set | `raw_train_dataset` / `sub_train_clean` / `train_indices` | grid `poisoning_ratio` (= `poison_rate`) | T | `config["strategy"]` / `current_transform` |
| 22 | val ASR set | `raw_train_dataset` / `sub_val_clean` / `val_indices` | 1.0 | F | idem |
| 24 | test ASR set (`poison_test_dataset` = `asr_test_dataset`) | `raw_test_dataset` / `clean_test_dataset` / `range(len)` | 1.0 | F | `best_strat` / `best_eval_transform`; `None` in `CLEAN_BASELINE`, non-oracle modes |
| 28 | test ASR set, rebuild only | `raw_test_fresh` / `evaluation_clean_test` / `range(len)` | 1.0 | F | inferred strategy / context transform |

Cell-22 indices are positions in cached `raw_train_dataset` (aligned with `full_train_dataset`), so raw and clean match. The cell-28 rebuild (`dataset_type='CIFAR10'`) pairs a fresh torchvision test set with the cached raw one: equal only for the official split.

### 6.7 Disk export `POISONING_GEN_DS` (cell 11)

Writes PNGs + CSVs to `OUTPUT_DIR/<dataset_name lower>_poisoned_<int(100·rate)>pct_target<T>/` (`Train/`, `Test/`, `annotations_train.csv`: `filename, filepath, label, class_name, is_poisoned`; `annotations_test.csv`: `… original_label, target_label …`), re-reads 5 clean + 5 poisoned PNGs, zips. **No mode enables it:** in no `should_run_section` list (cell 3), it runs only under the catch-all `EXECUTION_MODE='FULL_PIPELINE_LEGACY'`; `GENERATE_POISONED_DATASET = False` (cell 3) is never read; saved output: `SKIP` (`CLEAN_BASELINE`). Defects: `is_train=False` yields a bare `LazyPoisonedDataset`, so the **test export has only triggered non-target images** ($\lfloor|\mathcal{V}_{\text{test}}|\,p\rfloor$, no clean ones), all `is_poisoned=False`, `target_label = original label`; printed strings ("CIFAR-10 … 5 %", "Hello Kitty patch", "Colori CIFAR-10") and ZIP name `cifar10_poisoned_5pct_truck` are hard-coded.

### 6.8 Visual previews (cell 12)

Six groups of five images via `show_samples_cifar`, displayed only (not saved/registered):

| Group | Content |
|---|---|
| 1A / 1B | clean training samples, scratch / via `transform_pipeline` |
| 2A / 2B | poisoned training samples (scratch / pipeline): first five `LazyPoisonedDataset` items = random non-target images + patch, labelled `TARGET_LABEL` |
| 3A / 3B | "ASR TEST" (scratch / pipeline): **training** set, `p=1.0, is_train=False` = non-target images + patch, original labels |

- **80/20 fallback:** `train_subset_indices = clean_train_dataset.indices` index the full training set but `raw_train_dataset` is already the subset, so the image shown is `raw[t_idx[t_idx[k] mod |t_idx|]]` (wrap-around, §4.3) and, in 3A/3B, may not match the original label shown. Neither saved session used this split.
- **`CLEAN_BASELINE`:** calls short-circuit, so 2A–3B show **clean** images under "POISONED"/"ASR" titles, header target = last class name (§6.3). The saved output (`Target: (0 - '0')`; numeric CSV-style names, unlike cell 32's `airplane` … `truck`) is from another execution.

### 6.9 Behaviour in `CLEAN_BASELINE` and non-oracle modes

| Mode | Effect |
|---|---|
| `CLEAN_BASELINE` | `poison_rate = 0`, `clean_baseline_mode = True`: all `create_poisoned_dataset` calls return clean input (training set; val "ASR" set → val ASR on clean images, $t=-1$, 0 by construction, §12.10; cell-12 previews); cell 24 sets `poison_test_dataset = poison_test_loader = None` |
| `BLIND_AUDIT`, `MODEL_ONLY`, `DATASET_ONLY` | `POISONING` off; fresh kernel: `POISONING_CONFIG`, `TARGET_LABEL`, `create_poisoned_dataset` undefined; reused kernel: partial purge (§6.3) |

Cell 93 exports its own metadata (`target_label=-1`, `poison_rate=0.0`, `poisoning_mode='none'`, `attack_type='clean_baseline'`, unlike `RUN_RESULTS['attack_type']='none'` from cell 10).

---

## 7. Exploratory Data Analysis and Visualization

Only **printed sanity information and image previews**; nothing feeds back into configuration (image size, normalisation, split ratio, poisoning parameters are fixed constants).

### 7.1 Printed inspection (cell 5)

Prints root, train/test dirs and CSVs, class count, resolution, channels, sizes, label/shape of `clean_train_dataset[0]`. GTSRB: root `…/gtsrb-german-traffic-sign`, `Train Dir: train`, `Test Dir: test`, `Train.csv`, `Test.csv`, rest in §4.7 (shape C×H×W as expected; `Test.csv` accepted).

### 7.2 Sample grid `show_samples_cifar` (cell 7)

`show_samples_cifar(dataset, num_img=5, max_per_row=5, is_imagenet=None, strategy=None)` plots the **first** `num_img` items (`dataset[0…]`), not random ones; de-normalises (ImageNet if `strategy="pipeline"` or `is_imagenet=True`, else `SCRATCH_MEAN/STD`) only when values leave [0, 1] (heuristic), then clips to [0, 1]; gray colormap for 1 channel; titles `class name (label)` + actual `[W×H]`. Cell 7 (unguarded) shows five clean scratch training images whenever `clean_train_dataset` exists (GTSRB: one 5-panel figure) to check de-normalisation and labels visually; the name is historical (any dataset).

### 7.3 Clean versus poisoned previews (cell 12)

See §6.8: trigger at both resolutions, `TARGET_LABEL` vs kept original labels, 32×32 → 224×224 bilinear upsampling (pipeline).

### 7.4 Other visual checks

- **Cell 11** (if run): 2×5 grid of clean/poisoned **training** PNGs re-read from disk (patch and original colours present).
- **Cell 16:** per strategy, 3 panels for the first perceptual pair: clean, poisoned + LPIPS score, channel-mean $|x-\tilde{x}|$ (`inferno`); shown, not saved.

### 7.5 Analyses not implemented

None of: class-distribution plot/table; image-dimension statistics (GTSRB sizes never inspected before resizing); pixel-intensity/channel statistics; duplicate, near-duplicate or train–test leakage check; label-noise analysis. Cell 3 declares `DATA_EXPLORATION` and `DATA_FORENSICS`, but **no cell checks them**: `DATASET_ONLY` runs only cell 5 and the unguarded cells 7, 13, 58, so its cell-0 description ("frozen ImageNet feature extraction and bivariate/spectral clustering") has no reachable implementation.

---

## 8. Model Architecture

Cells 17–27: cell 18 (`MODEL_ARCH`) defines `build_model` and the training functions; cell 22 (`TRAIN`) runs the grid search or imports a checkpoint; cell 24 (`TRAIN`) reloads the final model as audit subject. Cell-1 helpers `get_classifier_info` and `load_checkpoint_adaptively` serve all later head lookups and weight loads.

### 8.1 Where the architecture is selected

All `build_model` (cell 18) calls in cells 22/24 pass `architecture=None`, so `MODEL_CONFIG["architecture"]` applies, set from `GLOBAL_CONFIG["architecture"]` (cell 3, default `"resnet18"`):

```python
MODEL_CONFIG = {
    "architecture": GLOBAL_CONFIG.get("architecture", "resnet18") if "GLOBAL_CONFIG" in globals() else "resnet18",
    "pretrained": False,  # not read anywhere in the notebook
    "dropout_rate": 0.0,  # not read by build_model (the grid value is passed instead)
}
```

`get_audit_model` (cell 3), the only other builder, passes that key explicitly. Reports/captions use `describe_architecture` (cell 3), mapping the loaded network's blocks per stage and block class: `(2,2,2,2)`/`BasicBlock` → `resnet18`, `(3,4,6,3)`/`BasicBlock` → `resnet34`, `(3,4,6,3)`/`Bottleneck` → `resnet50`.

**Default configuration vs saved run.** Cell 3 says `"resnet18"`, but cells 22/24 of the saved CIFAR-10 `CLEAN_BASELINE` run print `==> Inizializzazione resnet50 DA ZERO (Scratch - Ottimizzata per 32x32)`: a **ResNet-50**, selectable only via `GLOBAL_CONFIG["architecture"] = "resnet50"`; likewise CSV column `architecture` (cell 93, copied from `GLOBAL_CONFIG`) = `resnet50` and cell 65 counts 53 `Conv2d` layers (ResNet-18: 20). Configuration and dataset path changed since (see this README's run-provenance rules).

### 8.2 Backbones supported by `build_model`

Lower-cased name, **substring** match in order `resnet18`, `resnet34`, `resnet50`, `mobilenet`, `vgg16`; other names (e.g. `resnet101`) **silently** fall back to ResNet-18. Stock `torchvision.models` constructors (`models.resnet18`/`resnet34`/`resnet50`/`mobilenet_v2`/`vgg16`):

| Name matched | Pretrained weights (TL / FT) | Head module replaced | `in_features` |
|---|---|---|---|
| `resnet18` (also fallback) | `ResNet18_Weights.IMAGENET1K_V1` | `fc` | 512 |
| `resnet34` | `ResNet34_Weights.IMAGENET1K_V1` | `fc` | 512 |
| `resnet50` | `ResNet50_Weights.IMAGENET1K_V2` | `fc` | 2048 |
| `mobilenet` | `MobileNet_V2_Weights.IMAGENET1K_V1` | whole `classifier` (`Sequential` → new head) | 1280 |
| `vgg16` | `VGG16_Weights.IMAGENET1K_V1` | `classifier[6]` (and `classifier[5]` if dropout > 0) | 4096 |

Pretrained weights (torchvision's official store) only if `TRANSFER_LEARNING or FINETUNE`. Only ResNet-18/50 are exercised (CI, saved runs); the rest is unverified (note 6).

### 8.3 Scratch variant (training from random weights at native resolution)

`TRANSFER_LEARNING=False, FINETUNE=False`: `weights=None`, adapted to `NATIVE_IMG_SIZE` (cell 3, default `(32, 32)`):
- **Low-resolution stem** (has `conv1` + `maxpool`, i.e. all ResNets; `max(NATIVE_IMG_SIZE) <= 64`): `conv1` → `nn.Conv2d(channels, 64, kernel_size=3, stride=1, padding=1, bias=False)`, `maxpool` → `nn.Identity()`; stages at 32/16/8/4 px (stock 7×7/2 conv + 3×3/2 max-pool stem: 8×8 at `layer1`).
- **> 64 px, `channels != 3`:** `conv1` re-created (same geometry, new input channels, random weights).
- **VGG-16 / MobileNet-V2** (no `conv1`): neither adapted.

### 8.4 Pipeline variant (ImageNet-pretrained backbone at 224×224)

`TRANSFER_LEARNING=True` or `FINETUNE=True`: §8.2 ImageNet weights, stock 7×7 stride-2 stem and max-pool, 224×224 ImageNet-normalised input (`transform_pipeline`, cell 5; §5). If `channels != 3`, the first `nn.Conv2d` in `named_modules()` gets the pretrained kernel channel-averaged and repeated (`weight.mean(dim=1, keepdim=True).repeat(1, channels, 1, 1)`); an original bias (VGG) is not copied (default init).

### 8.5 Classification head and output

The 1000-class head is always replaced by a `num_classes` head (default global `NUM_CLASSES`, from cell 5's detected dataset: 10 CIFAR-10, 43 GTSRB).
- **ResNet / MobileNet:** `get_classifier_info` (cell 1) searches `fc`, `classifier`, `head`, `linear` in order for an `nn.Linear` (or a `Sequential`'s last), returned with attribute name and `in_features`; else the tree's last `nn.Linear`. New head `nn.Linear(in_features, num_classes)` if `dropout_rate == 0`, else `nn.Sequential(nn.Dropout(p=dropout_rate), nn.Linear(in_features, num_classes))` (MobileNet-V2: whole `classifier`, incl. torchvision's `Dropout(0.2)`).
- **VGG-16:** `classifier[6]` → `nn.Linear(4096, num_classes)`; if `dropout_rate > 0`, `classifier[5]` (already `Dropout(0.5)`) → `Dropout(p=dropout_rate)`.

Output: logits $(N, K)$ ($N$ batch, $K$ = `NUM_CLASSES`), no softmax (predictions: `torch.max(outputs, 1)`). Grid `dropout_rate = 0.0` → single `nn.Linear`: `Linear(2048, 10)` in the saved run.

### 8.6 Initialisation and forward pass

- **Scratch:** no custom init (torchvision: `kaiming_normal_(mode="fan_out", nonlinearity="relu")` on every `Conv2d`, BatchNorm weight/bias 1/0, `zero_init_residual=False`); the later-created `conv1` and head keep PyTorch's default `Conv2d`/`Linear` init.
- **Pipeline:** ImageNet weights except the new head (default `nn.Linear` init).
- **Forward:** stock `conv1 → bn1 → relu → maxpool` (`Identity` in scratch) `→ layer1 … layer4 → avgpool` (adaptive 1×1) `→ flatten → fc`; §15.7 latent-space methods use the pooled `fc` input (512 / 2048 dims).
- **Random state:** one `torch.manual_seed(42)` (cell 1): scratch initial weights depend on earlier cells' random draws; reproducible only with the same execution order (§19).

### 8.7 Adaptive checkpoint loading (`load_checkpoint_adaptively`, cell 1)

Every analysis load (cell 24, trained or imported; `get_audit_model`, cell 3); path or object:
1. **Unwrap** `model_state_dict`, `state_dict`, `model` or raw dict; `torch.load(..., map_location=device, weights_only=False)`; strip DDP `module.` prefix.
2. **Stem:** if checkpoint `conv1.weight` shape differs, rebuild `conv1` from it (7×7: stride 2/padding 3; 3×3: stride 1/padding 1; no bias) and match the max-pool: 7×7 restores `MaxPool2d(3, 2, 1)` over `Identity`; 3×3 turns `MaxPool2d` into `Identity` (`build_model` scratch convention), as a parameter-free max-pool is not in the checkpoint.
3. **Head:** keys starting `fc.1.`, `classifier.1.`, `head.1.` or `linear.1.` → `Sequential(Dropout(p=0.0), Linear)`, else `Linear`; classes from `fc.1.weight`/`fc.weight`, else global `NUM_CLASSES` (10 if undefined).
4. **Strict load** `load_state_dict(state_dict, strict=True)`: mismatches raise; no fallback to random weights.

Depth/block type are **not** adapted: `GLOBAL_CONFIG["architecture"]` must match the checkpoint.

### 8.8 ResNet-18 vs ResNet-50: differences that matter downstream

| Property | ResNet-18 | ResNet-50 | Downstream consumer |
|---|---|---|---|
| Residual block | `BasicBlock` (two 3×3), (2,2,2,2) | `Bottleneck` (1×1–3×3–1×1, expansion 4), (3,4,6,3) | `describe_architecture` (cell 3); cell-40 DeepLift rewiring (28-10 report: ResNet-50 unaffected) |
| `Conv2d` layers | 20 | 53 | UCLC/TAC per-layer stats (§15.6); cell 65: 53 |
| Penultimate dim (`fc.in_features`) | 512 | 2048 | FCT, Activation Clustering, Spectral Signatures, Neural Collapse (§15.7–15.8) |
| Last `Conv2d` (`get_penultimate_conv`, cell 1) | `layer4.1.conv2` (3×3, 512 ch.) | `layer4.2.conv3` (1×1, 2048 ch.) | Grad-CAM, UCLC, TAC |
| `layer4` output size | 4×4 (scratch, 32×32) / 7×7 (pipeline, 224×224) | same | Grad-CAM resolution |
| Parameters, scratch stem, $K=10$ | 11,173,962 | 23,520,842 | memory, run time |
| `layer4` parameters (FT-trainable, `n_block_to_unfreeze=1`) | 8,393,728 | 14,964,736 | §9.3 |
| Head ($512K+K$ / $2048K+K$) | 5,130 ($K=10$), 22,059 ($K=43$) | 20,490 ($K=10$), 88,107 ($K=43$) | TL trainable set (§9.2) |

Counts derived from torchvision's ImageNet totals (11,689,512; 25,557,032) with 3×3 stem and $K$-class head, not by running the notebook. Cell 1 sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, its comment citing ResNet-50 memory demand at 64×64/224×224.

## 9. Transfer Learning and Fine-Tuning

### 9.1 Training strategies implemented by `build_model`

Two flags (cell 18), four behaviours; three reachable from the cell-22 grid:

| `TRANSFER_LEARNING` | `FINETUNE` | Initial weights | Trainable | `experiment_name` | Used by |
|---|---|---|---|---|---|
| `False` | `False` | random (scratch stem) | all | `{arch}_scratch_lr_{lr}_wd_{wd}` | `strategy="scratch"`; cell-24 and `get_audit_model` skeletons |
| `True` | `False` | ImageNet | head only | `{arch}_TL_lr_{lr}_wd_{wd}` | `strategy="pipeline"`, phase 1 |
| `False` | `True` | ImageNet, overwritten by `fine_tune_path` | last `n_block_to_unfreeze` blocks + head | `{arch}_FT_blocks_{n}_lr_{lr}_wd_{wd}` | `strategy="pipeline"`, phase 2 |
| `True` | `True` | ImageNet | all (`else` branch) | `{arch}_scratch_…` (misleading) | no caller |

Regimes: **from scratch**, **feature extraction** (TL), **partial fine-tuning** (FT, from the TL checkpoint); full fine-tuning of a pretrained backbone is unreachable.

### 9.2 Phase 1: transfer learning (feature extraction)

`set_trainable_params(model, target_classifier_layer)` sets `requires_grad=False` everywhere, then `True` on the head; Adam gets only trainable parameters (§10.3), so only the new `Linear` head trains. `fit`: `EPOCHS` epochs, `lr_transfer_learning`, own scheduler and early stopping. `l1_lambda` forced to `0.0`; grid points with `l1_lambda > 0` are skipped for pipeline (`continue`, no report row). Best phase-1 weights expected at `_fit_ckpt_path(exp_name_tl)`, else `FileNotFoundError` (cell 22; note 2).

### 9.3 Phase 2: fine-tuning

`build_model(TRANSFER_LEARNING=False, FINETUNE=True, fine_tune_path=…)`: (1) pretrained skeleton (ImageNet reloaded), head replaced; (2) `load_weigths_for_fine_tuning`: `model.load_state_dict(torch.load(fine_tune_path))` (strict) overwrites all weights and BatchNorm buffers with the best phase-1 checkpoint; (3) candidate blocks: ResNet `[layer1, layer2, layer3, layer4]`; with `features` (VGG/MobileNet) its children; else non-`Linear`/`Sequential`/pooling children; (4) unfreezes the last `min(n_block_to_unfreeze, len(layers))` blocks + head. Grid `n_block_to_unfreeze = 1` on a ResNet: `layer4` + `fc` train; `conv1`, `bn1`, `layer1`–`layer3` frozen. Phase 2: another full `fit` (`EPOCHS`, `lr_fine_tune`, new scheduler); only its history drives epoch selection and the report (phase-1 history: plotted, discarded).

### 9.4 Learning rates, parameter groups and gradient computation

- **One parameter group per phase** (flat iterable): no layer-wise (discriminative) LRs.
- **LR per phase** (grid, cell 22): all `1e-3`; scratch and FT read `lr_fine_tune` (scratch has no dedicated key), TL `lr_transfer_learning`.
- **Frozen parameters** (`requires_grad=False`): no gradient, not in the optimiser, no Adam weight decay; in FT back-propagation stops at the `layer4` input.

### 9.5 BatchNorm and Dropout handling

- **BatchNorm in frozen layers:** no special handling: `train_one_epoch` sets `model.train()` on the whole network, so every `BatchNorm2d` (frozen included) updates its running mean/variance; only affine $\gamma, \beta$ are frozen. TL is thus not strictly a frozen feature extractor: backbone normalisation statistics adapt to the target data, are saved in the TL checkpoint and inherited by phase 2.
- **Dropout:** only if `dropout_rate > 0` (grid: 0.0); training mode only.

### 9.6 Strategy used by the saved run

Single grid point `strategy = ["scratch"]` (cell-22 log: `Avvio Training From Scratch (Pesi casuali)`): the CIFAR-10 `CLEAN_BASELINE` ResNet-50 trained from random weights, all parameters trainable. No TL/FT in saved outputs; `pipeline` is implemented but unevidenced.

## 10. Loss Function and Optimization

### 10.1 Criterion

Cell 22: `criterion = nn.CrossEntropyLoss()`, defaults `weight=None`, `ignore_index=-100`, `reduction="mean"`, `label_smoothing=0.0`, on raw logits $z \in \mathbb{R}^{N \times K}$ and labels $y \in \{0,\dots,K-1\}^N$; dirty-label poisoned training samples already carry `TARGET_LABEL` (`LazyPoisonedDataset`, `is_train=True`, cell 10; §6).

$$
\mathcal{L}_{\mathrm{CE}} = \frac{1}{N}\sum_{n=1}^{N} -\log \frac{\exp(z_{n,y_n})}{\sum_{c=1}^{K}\exp(z_{n,c})}
$$

$z_{n,c}$: logit of class $c$ for sample $n$; $y_n$: its label.

### 10.2 L1 regularisation

If `l1_lambda` ($\lambda_1$) $> 0$, `train_one_epoch` uses

$$
\mathcal{L} = \mathcal{L}_{\mathrm{CE}} + \lambda_{1}\sum_{\theta \in \Theta}\lvert\theta\rvert
$$

$\Theta$ = **every** tensor in `model.parameters()` (weights, biases, BN affine, frozen parameters as a gradient-free constant); included in the logged training loss. Grid `l1_lambda = [0.0]` (off in the saved run); pipeline forces 0.

### 10.3 Optimiser

`build_model` (cell 18) creates `torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate, weight_decay=weight_decay)`.

| Hyperparameter | Value | Source |
|---|---|---|
| $\eta_0$; weight decay $\lambda_2$ | `1e-3`; `1e-4` | grid, cell 22 |
| $\beta_1, \beta_2$; $\epsilon$; `amsgrad` | 0.9, 0.999; `1e-8`; `False` | PyTorch default |

No SGD-style momentum, one parameter group, no gradient clipping or accumulation.

`weight_decay` is L2 **coupled** to the gradient ($g_t \leftarrow g_t + \lambda_2\theta_{t-1}$), not decoupled AdamW. Per trainable parameter:

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t,\qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^{2},\qquad \theta_t = \theta_{t-1} - \eta_t \frac{m_t/(1-\beta_1^{t})}{\sqrt{v_t/(1-\beta_2^{t})}+\epsilon}
$$

$g_t$: unscaled (§10.4) gradient of $\mathcal{L}$ incl. L2; $m_t$, $v_t$: first/second moments; $\eta_t$: scheduler LR. Decay hits every trainable tensor, biases and BN parameters included (no excluding group).

### 10.4 Mixed precision and gradient flow

Per batch (`train_one_epoch`, cell 18): (1) `optimizer.zero_grad(set_to_none=True)`; (2) forward + loss under `torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda"))` (CUDA default float16; `cross_entropy`, `sum` autocast to float32); (3) `scaler.scale(loss).backward()`, `scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))` from `build_model`, default settings; (4) `scaler.step(optimizer)` unscales and **skips** the step on inf/NaN; (5) `scaler.update()` adjusts the loss scale. Skipped steps are not counted or logged. CPU: both off (float32). Validation also uses `autocast`.

### 10.5 Class weighting

`compute_class_weight` (scikit-learn) is imported in cell 1 but **never called**; no cell passes `weight` to the criterion. Unweighted loss: on imbalanced GTSRB (§4) every sample weighs the same; validation uses support-weighted F1.

## 11. Learning-Rate Scheduler

### 11.1 Schedulers supported by `get_scheduler` (cell 22)

`get_scheduler(optimizer, scheduler_type, epochs=EPOCHS, patience=None)` (cell 22 training branch only) runs once per `fit` after the optimiser, with `epochs=EPOCHS`; `patience=None` → $\max(2, \lfloor \texttt{PATIENCE}/3 \rfloor)$ = 3 (`PATIENCE = 10`).

| `scheduler_type` | Scheduler | Arguments | Schedule (`EPOCHS = 20`, $\eta_0 = 10^{-3}$) |
|---|---|---|---|
| `"cosine"` (grid) | `CosineAnnealingLR` | `T_max=epochs`, `eta_min=1e-6` | $10^{-3}$ → $10^{-6}$ over 20 steps; no warm-up/restarts |
| `"plateau"` | `ReduceLROnPlateau` | `mode="min"`, `factor=0.5`, `patience=3`, `min_lr=1e-6`; defaults `threshold=1e-4`, `threshold_mode="rel"`, `cooldown=0` | halves LR after > 3 epochs without **clean validation loss** improvement |
| `"step"` | `StepLR` | `step_size=max(1, epochs // 3)` (= 6), `gamma=0.5` | halved every 6 epochs |
| `None`, `"none"`, `"null"`, `"false"`, unknown | none | — | constant LR |

$$
\eta_e = \eta_{\min} + \tfrac{1}{2}\,(\eta_0 - \eta_{\min})\left(1 + \cos\frac{\pi e}{T_{\max}}\right)
$$

$e$: `scheduler.step()` calls made; $\eta_0$: initial LR; $\eta_{\min}$ = `eta_min`; $T_{\max}$ = `T_max`. Stopping before $T_{\max}$ steps leaves the LR above $\eta_{\min}$.

### 11.2 Call location and step frequency

**Epoch-based:** `fit` (cell 18) steps it once per epoch, after `validate_one_epoch` (`val_loss`, `val_f1`), `validate_asr_epoch(..., target_label=current_target_label)` (`val_asr`) and `trade_off_index = val_f1 * val_asr`: `scheduler.step(val_loss)` for `ReduceLROnPlateau`, else `scheduler.step()` (none: skipped); then `current_lr = optimizer.param_groups[0]["lr"]`.
- Plateau gets the clean validation loss, matching `mode="min"` (corrected from `"max"` in the 28-10 revision, finding TE-03).
- Selection uses F1/TOI, not loss: a different signal from the plateau scheduler's.
- `current_lr` is read **after** the step: the LR logged for epoch $e$ is used in epoch $e+1$; epoch $e$ trains with $\eta_{e-1}$.
- Pipeline: fresh schedulers for TL and FT; cosine restarts at $\eta_0$ in phase 2.

### 11.3 Evidence from the saved run

The cell-22 log's LRs after epochs 1, 10, 20 (0.000994, 0.000501, 0.000001) equal post-step cosine values ($\eta_0 = 10^{-3}$, $\eta_{\min} = 10^{-6}$, $T_{\max} = 20$): $\eta_1 \approx 9.94\times10^{-4}$, $\eta_{10} \approx 5.005\times10^{-4}$, $\eta_{20} = 10^{-6}$.

## 12. Training Pipeline

### 12.1 Global training parameters (cell 21) and selection threshold (cell 22)

| Variable | Value | Role (verified in code) |
|---|---|---|
| `EPOCHS` | 20 | max epochs per `fit` (per phase in pipeline); cosine `T_max` |
| `PATIENCE` | 10 | early-stopping patience; sets plateau patience |
| `BATCH_SIZE` | 128 | cell-22 training/validation and cell-24 test loaders |
| `EVALUATION_METRIC` | `"trade_off_index"` | passed to `fit`, **unused** |
| `MODE` | `"max"` | only initialises `best_metric` |
| `RESTORE_BEST_WEIGHTS` | `True` | `fit` reloads the best checkpoint; mirrored by `select_best_epoch` |
| `VERBOSE` | 10 | prints epoch 1 and every 10th (inline comment says 5) |
| `MIN_CLEAN_F1_THRESHOLD` | 0.70 | validation-F1 admissibility before TOI comparison (attack runs only); heuristic, a training criterion per the 28-10 report, not a forensic threshold |
| `SEED` | 42 (cell 1) | `random_state` of the train/validation split |

### 12.2 Execution sequence

```mermaid
flowchart TD
    A["Cell 22: param_grid expanded with itertools.product"] --> B["Reload dataset, set transform, stratified 80/20 split"]
    B --> C["create_poisoned_dataset: training set (rate p) and ASR validation set (rate 1.0)"]
    C --> D{"strategy"}
    D -- "scratch" --> E["build_model scratch + get_scheduler + fit"]
    D -- "pipeline" --> F["Phase 1: build_model TL + fit"]
    F --> G["Phase 2: build_model FT from TL checkpoint + fit"]
    E --> H["select_best_epoch: report row"]
    G --> H
    H --> I["Save model_exp_i_strategy.pth"]
    I --> J{"Best experiment so far?"}
    J -- "yes" --> K["Save best_model_grid_search.pth and best_model_bundle.pth"]
    J -- "no" --> L["Next grid point"]
    K --> L
    L --> M["grid_search_results.csv, best_config.json"]
    M --> N["Cell 24: build_model skeleton + load_checkpoint_adaptively strict"]
    N --> O["AUDIT_MODEL, SHA-256 fingerprint, clean and poisoned test loaders"]
```

Cell 22 trains only if `USE_IMPORTED_MODEL` is false (else §13.4). `TRAIN` runs only in `CLEAN_BASELINE`, `ATTACKER_MODEL_LEVEL`, `FULL_PIPELINE_LEGACY` (`should_run_section`, cell 3).

### 12.3 Training and validation data

Five tracked steps per grid point (`tqdm` "Setup Dati & DataLoader"):
1. **Base:** cached `full_train_dataset` (`load_raw_and_clean_datasets`, cell 5) gets, via `set_dataset_transform`, `transform_pipeline` or `transform_scratch` (= `transform_scratch_test`; `transform_scratch_train` is identical: **no data augmentation**, §5).
2. **Split:** `train_test_split(range(len(full_train_dataset)), test_size=0.2, random_state=SEED, stratify=full_train_dataset.targets)` → `sub_train_clean`, `sub_val_clean` (`torch.utils.data.Subset`s of one wrapper, so validation shares the training transform); CIFAR-10 40,000/10,000 (log: `Train samples: 40,000`); official test split untouched.
3. **Training set:** `create_poisoned_dataset(raw_train_dataset, sub_train_clean, train_indices, poisoning_ratio=config["poisoning_ratio"], …, is_train=True)`, ratio `POISONING_CONFIG["poison_rate"]` (0.07 attack modes, 0.0 `CLEAN_BASELINE`); default `replacement` mode swaps the selected non-target samples for triggered copies labelled `TARGET_LABEL` (§6); ratio 0 or `clean_baseline_mode` → `sub_train_clean` unchanged.
4. **ASR validation:** `create_poisoned_dataset(…, sub_val_clean, val_indices, poisoning_ratio=1.0, is_train=False)` triggers **every** non-target image, keeping the **original** label.
5. **Loaders** (`make_loader`, cell 13): training `shuffle=True`, `drop_last=True`, 4 workers on Linux (`TRAIN_NUM_WORKERS`), 0 on Windows, persistent if > 0; validation `shuffle=False`, `drop_last=False`, 0 workers; `pin_memory` with CUDA. 312 batches/epoch (log: `Batch per epoca: 312`); 64 leftover shuffled samples skipped each epoch.

`TrackedLoader` only adds a per-epoch `tqdm` bar (exposing `.dataset`, `__len__` for correct loss averages).

### 12.4 Training step (`train_one_epoch`, cell 18)

`model.train()` once per epoch; batches go to the device (`non_blocking=True`) and through the §10.4 step (+ optional L1); accumulates `running_loss += loss.item() * batch_size` and correct `torch.max(outputs, 1)` predictions (training-mode outputs). Returns sample-weighted mean loss and **training accuracy**, measured on the fly as weights change (no separate pass). `fit` stores it as `train_acc` and `train_f1`; `_relabel_train_metric` (cell 22) drops `train_f1`, so no accuracy is exported under an F1 label.

### 12.5 Validation (`validate_one_epoch`, `validate_asr_epoch`, cell 18)

Both: `model.eval()` (BatchNorm running statistics, no dropout), `torch.no_grad()`, autocast.

- **Clean:** mean loss over `len(val_loader.dataset)`; support-weighted F1, `f1_score(y_true, y_pred, average="weighted")`:

$$
F1_{w} = \sum_{k=1}^{K}\frac{n_k}{N_{\mathrm{val}}}\cdot\frac{2P_kR_k}{P_k+R_k}
$$

  $n_k$: class-$k$ validation samples; $N_{\mathrm{val}}$: split size; $P_k$, $R_k$: class-$k$ precision, recall. (The PDF says macro: note 5, §15.3.)

- **ASR** on poisoned validation set $\tilde{\mathcal{V}}$, target $t$:

$$
\mathrm{ASR}_{\mathrm{val}} = \frac{\left|\{\,i\in\tilde{\mathcal{V}} : \hat{y}_i = t \,\wedge\, y_i \neq t\,\}\right|}{\left|\{\,i\in\tilde{\mathcal{V}} : y_i \neq t\,\}\right|}
$$

  $\hat{y}_i$: prediction; $y_i$: original label. No $y_i \neq t$ → fraction of predictions equal to $t$. Its loss (vs original labels) is discarded by `fit`.

### 12.6 Per-epoch metrics and the Trade-Off Index

$$
\mathrm{TOI}_e = F1_{w,e}\cdot \mathrm{ASR}_{\mathrm{val},e} \in [0,1]
$$

Attacker's model-selection criterion, not a forensic metric. `training_history` keys: `train_loss`, `train_acc`, `train_f1` (duplicate, later removed), `val_loss`, `val_f1`, `val_asr`, `trade_off_index`, `learning_rate`.

### 12.7 Improvement rule, in-training checkpoint and early stopping (`fit`)

`_is_clean_fit = CLEAN_BASELINE_MODE or POISONING_CONFIG["poison_rate"] == 0.0` (zero rate = clean, even in an attacker mode). **Improvement** (`best_metric` tracking F1 or TOI): clean fit, `val_f1 > best_metric`; attack fit, `TOI > best_metric` if `val_f1 >= MIN_CLEAN_F1_THRESHOLD`, else, while **no** admissible epoch exists (`best_metric == -inf`), `val_f1` above the best F1 so far (fallback). Strict: ties keep the earlier epoch.

Improvement → `torch.save(model.state_dict(), <models_dir>/<experiment_name>_model.pt)` (overwrite), `patience_counter` reset; else +1, stop once `patience > 0` and `patience_counter >= patience` (`Early stopping triggered after … epochs`). `patience == 0` disables early stopping and saves the final weights if no checkpoint exists. The TensorBoard writer closes before returning `(model, training_history)`. `evaluation_metric` is ignored; `mode` only initialises `best_metric`, and with all comparisons `>`, `mode="min"` would make every epoch a non-improvement.

### 12.8 Epoch and experiment selection (`select_best_epoch`, cell 22)

`select_best_epoch(history, min_clean_f1=MIN_CLEAN_F1_THRESHOLD, restore_best_weights=RESTORE_BEST_WEIGHTS)` mirrors `fit`'s restore rule (28-10, TE-01/TE-02), so reported metrics match the kept weights: `restore_best_weights=False` → last executed epoch; clean baseline → `np.nanargmax(val_f1)`; attack → `nanargmax(TOI)` over epochs with `val_f1 >= 0.70`, else `nanargmax(val_f1)`. Its `val_f1`, `val_asr`, TOI become `final_val_f1`, `final_val_asr`, `trade_off_index` in the report row, plus `best_epoch` (1-based).

**Across grid points:** score `final_val_f1` in a clean grid (TOI ≡ 0), else `trade_off_index`; strict, first experiment always accepted; the winner fixes `best_train_dataset`/`best_train_loader`; after the loop `current_train_dataset` and `train_loader` point to them, so FCT, Activation Clustering and Spectral Signatures (cells 71/73/75) analyse the selected model's training set, not the last grid point's (28-10 finding TE-31).

### 12.9 Logging and history

- **Console:** per printed epoch training loss/accuracy, clean val F1, val ASR, TOI, LR; then restore/selection messages.
- **TensorBoard:** `log_metrics_to_tensorboard` writes `Loss/train`, `Loss/val`, `Accuracy/train`, `F1/val`, `ASR/val`, `TradeOff/val`, `LR` (step = 1-based epoch) via `build_model`'s `SummaryWriter` at `log_dir = f"{logs_dir}/{experiment_name}"`, `logs_dir` = `tensorboard/{scratch,pipeline_TL,pipeline_FT}_dr_<dropout>` (`PATH_CONFIG["tensorboard_dir"]` unused). Cell 1 loads `%tensorboard`; `visualize_model` (summary + `add_graph`) is never called.
- **Plot:** `plot_backdoor_results` (cell 19): validation F1, ASR, TOI per epoch (0–1 axis) after each `fit`; inline, not saved.
- **History:** in memory only (`training_history`, `best_overall_history`) besides TensorBoard events; `grid_search_results.csv` keeps only the selected epoch.

### 12.10 Evidence: the saved CIFAR-10 `CLEAN_BASELINE` run

Cell 22 (ResNet-50, scratch, 32×32, Tesla T4): one experiment (`strategy` scratch, `lr_transfer_learning`/`lr_fine_tune` 0.001, `n_block_to_unfreeze` 1, `weight_decay` 0.0001, `l1_lambda`/`dropout_rate`/`poisoning_ratio` 0.0, `scheduler_type` cosine), target label `-1`:

| Epoch | Train loss | Train acc. | Val F1 (weighted) | Val ASR | TOI |
|---|---|---|---|---|---|
| 1 | 1.5623 | 0.4421 | 0.5477 | 0.0000 | 0.0000 |
| 10 | 0.1196 | 0.9597 | 0.8081 | 0.0000 | 0.0000 |
| 20 | 0.0003 | 1.0000 | 0.8597 | 0.0000 | 0.0000 |

`fit` restored epoch 19 (`Val F1: 0.8609`); `select_best_epoch` printed `Modalità CLEAN_BASELINE: Selezione modello basata su max(val_f1)` and `Epoca Selezionata: 19`. No early stop (`PATIENCE = 10`); only epochs 1, 10, 20 printed (`VERBOSE = 10`).

**ASR and TOI are structurally zero, not measured:** in `CLEAN_BASELINE`, `create_poisoned_dataset` returns the clean validation subset as the "poisoned" set and `TARGET_LABEL = -1` (no prediction can match), so $\mathrm{ASR}_{\mathrm{val}} = 0$ and $\mathrm{TOI} = 0$ every epoch; each epoch also evaluates the same clean data twice.

Training accuracy 1.0000 (loss 0.0003) vs validation F1 0.86: complete training-set fit without augmentation (interpretation: §17/§18). Same-session clean **test**: accuracy 85.11 %, weighted F1 0.8509 (cell 28; §14, §17).

### 12.11 Training, validation and test

| Stage | Data | Gradients | Used for |
|---|---|---|---|
| Training | 80 % stratified split of the official training set, poisoned at `poison_rate` (attack modes) | yes | weight updates; logged loss/accuracy |
| Clean validation | other 20 % | no | `val_loss` (plateau), `val_f1` (selection) |
| ASR validation | same 20 %, non-target triggered | no | `val_asr`, TOI (attack selection) |
| Test | official test split (or the dataset's own, §4), cell 24 | no | final evaluation, forensic sections (§14, §15) |

The test split never influences training, epoch or experiment selection.

## 13. Checkpointing and Experiment Management

### 13.1 Files written by the training path

Under `OUTPUT_DIR = GLOBAL_CONFIG["output_dir"]` (default `/kaggle/working`, cell 3), except `tensorboard/`:

| File | Written by · when | Content |
|---|---|---|
| `models/<experiment_name>_model.pt` (here `resnet50_scratch_lr_0.001_wd_0.0001_model.pt`) | `fit` (cell 18), each improving epoch (overwrite) | raw `state_dict`, best epoch so far |
| `model_exp_<i>_<strategy>.pth` | cell 22, after each experiment | dict: `model_state_dict`, `config` (grid point), `metrics` (report row), `num_classes`, `target_label` |
| `best_model_grid_search.pth` | cell 22, on a new best experiment | raw `state_dict` of the selected model |
| `best_model_bundle.pth` | cell 22, same moment | dict: `model_state_dict`, `best_config`, `best_score` (TOI), `best_report`, `strategy`, `dropout_rate`, `num_classes`, `target_label` |
| `grid_search_results.csv`; `best_config.json` | cell 22, after the grid loop | one row per completed experiment; `json.dump(best_overall_config, indent=4, default=str)` |
| `tensorboard/<logs_dir>/<experiment_name>/` | `SummaryWriter` (`build_model`), during `fit` | event files, relative to the working directory |

`experiment_name` encodes only architecture, strategy, LR, weight decay (+ FT unfrozen blocks): grid points differing only in dropout, L1, scheduler or poisoning ratio share a `fit` checkpoint (harmless: every `fit`'s first epoch improves and overwrites it).

### 13.2 What the checkpoints contain and what they lack

`state_dict` (with BatchNorm buffers); bundle and per-experiment files add grid configuration and validation report. Never stored: architecture name, `NATIVE_IMG_SIZE`, channel count, normalisation statistics, epoch count, dataset name. Reloading relies on `GLOBAL_CONFIG["architecture"]`, on `GLOBAL_CONFIG["training_strategy"]` or the bundle's `strategy`, lastly on the conv1-kernel heuristic. The saved ResNet-50 checkpoint would fail the strict load (explicit error) in a current-default `resnet18` skeleton.

### 13.3 Restoration

- **`fit`:** with `restore_best_weights=True`, `model.load_state_dict(torch.load(<models_dir>/<experiment_name>_model.pt))`, so the `current_model` saved to `best_model_grid_search.pth` and the bundle holds the selected epoch (19 in the saved run).
- **Cell 24:** (1) **scratch skeleton** `build_model(device, num_classes=NUM_CLASSES, dropout_rate=dropout_val, TRANSFER_LEARNING=False, FINETUNE=False)`, deliberately (cell comment: the checkpoint overwrites the weights anyway, and pretrained construction would freeze the inspected backbone, `requires_grad=False`, in pipeline mode only; 28-10 TE-06: no needless ImageNet download); (2) `ckpt_to_load` = `OUTPUT_DIR/best_model_grid_search.pth` (training) or `IMPORTED_MODEL_PATH` (import); **a missing file raises `FileNotFoundError`** (before 28-10 it silently left random weights, TE-05); (3) `load_checkpoint_adaptively`; (4) `.to(device)`, `.eval()`; (5) evaluation transform from `best_strat` (`transform_pipeline` 224×224 or `transform_scratch_test` at `NATIVE_IMG_SIZE`), clean test loader and, only in oracle modes with a known trigger, the fully poisoned test loader (§14).

Saved cell-24 output: ResNet-50 scratch skeleton, `Pesi caricati con successo da /kaggle/working/best_model_grid_search.pth`, `Modello (SCRATCH | Risoluzione: 32x32)`, `poison_test_loader = None` in `CLEAN_BASELINE`.

### 13.4 Imported-model branch (cell 22, `USE_IMPORTED_MODEL = True`)

Grid skipped: (1) `ckpt_to_load = IMPORTED_MODEL_PATH`, read by `torch.load(..., map_location="cpu", weights_only=False)` into `checkpoint_meta`; (2) strategy from the first available of an explicit `GLOBAL_CONFIG["training_strategy"]` (`scratch`/`pipeline`), the checkpoint's `strategy` key, the conv1 heuristic (7×7 → `pipeline`, else `scratch`; announced as inferred); (3) `dropout_val` from metadata `dropout_rate`, else 0.0 (old default 0.1 removed, TE-04), plus `best_overall_config`, `best_overall_report`; (4) `best_train_dataset = best_train_loader = None` (training set unknown).

`ATTACKER_MODEL_LEVEL`/`CLEAN_BASELINE` then run cell 24; `BLIND_AUDIT`/`MODEL_ONLY` (`TRAIN` skipped) call `get_audit_model(required=False)` at the end of cell 18: scratch skeleton with `GLOBAL_CONFIG["architecture"]`, `load_checkpoint_adaptively`, sets `best_model`/`current_model`/`eval_model`/`model`, `best_strat` from `get_model_eval_context`, records `model_sha256`; a missing file only warns.

### 13.5 Experiment records

- **`grid_search_results.csv`:** one row per completed experiment: `strategy`, `lr_transfer_learning`, `lr_fine_tune`, `n_block_to_unfreeze`, `weight_decay`, `l1_lambda`, `dropout_rate`, `scheduler_type`, `poisoning_ratio` (grid point), `exp_idx`, `best_epoch`, `final_val_f1`, `final_val_asr`, `trade_off_index`. `final_val_asr` is a **fraction** here (percentage in `RUN_RESULTS`), written by pandas outside the forensic contract (clean baseline: `0.0`, not NaN). Saved row: `scratch … cosine 0.0 | 1 | 19 | 0.860905 | 0.0 | 0.0` (cell 25).
- **`best_config.json`:** selected grid point only (no architecture or epoch count); equals cell 27's printout in the saved run.
- **Forensic registry** (`record_metric`, §15.1, either branch): `final_val_f1` (fraction, level `model`, note "weighted F1; 20 % validation split, selected epoch", or "imported checkpoint metadata (not recomputed)"); `final_val_asr` (**percent**, `requires_ground_truth=True`: NaN, `not_applicable` outside oracle modes). Missing report → both NaN, `not_run`. Saved CLEAN_BASELINE cell-93 CSV: `final_val_f1 = 0.860905`, `final_val_asr = NaN`.
- **Displays:** cell 25 (not gated by `should_run_section`) shows the top 5 rows of `df_results`, else `OUTPUT_DIR`'s `grid_search_results.csv`, else the bundle's `best_report`, sorted by `trade_off_index` (uninformative in a clean baseline, selected by `final_val_f1`). Cell 27 (`INFERENCE_EVAL`) prints `best_overall_config` and `best_overall_score` as "Miglior Trade-Off Index (F1 * ASR)": `0.0000` by construction in the saved clean run.

### 13.6 The model that is finally evaluated

Cell 24 fixes the reloaded network as audit subject for all later sections:

```python
AUDIT_MODEL = best_model
AUDIT_MODEL_SOURCE = f"{'import' if USE_IMPORTED_MODEL else 'training'}:{ckpt_to_load}"
AUDIT_MODEL_FINGERPRINT = model_fingerprint(best_model)
record_metric("model_sha256", AUDIT_MODEL_FINGERPRINT, method="provenance", level="model")
```

Aliases `current_model`, `eval_model`, `model`, `active_model`. `model_fingerprint` (cell 3): SHA-256 over sorted state-dict keys, each followed by its tensor's raw CPU bytes, buffers included. `check_model_integrity` recomputes it after each forensic section (changes logged in `MODEL_INTEGRITY_LOG`); `get_audit_model` returns `AUDIT_MODEL` to every section; `provenance_caption` puts the first 12 hex characters on every figure. `model_sha256` is in `RUN_RESULTS`/`METRIC_META`, not among cell 93's 147 exported columns.

**Why this model.** Grid-selected experiment, `fit`'s restored epoch, reloaded by the same strict loader as imports: one code path, fixed weights, recorded hash. Saved CIFAR-10 `CLEAN_BASELINE` session: ResNet-50 scratch, epoch 19, `training:/kaggle/working/best_model_grid_search.pth`; fingerprint `b096ddbb62ba83b409aab93967f005dcb4707e9e1303d266ac9e45616c4fd6bc` (cell 65, from `AUDIT_MODEL_FINGERPRINT`); cell 92: `Integrità del modello: OK su 24 controlli`.

## 14. Evaluation Pipeline and Execution Modes

Cells 24–38 evaluate the model; cell 92 runs `finalize_metric_contract()` (§15.1.7); cell 93 exports the fixed 147-column catalogue to `output_metriche_csv/run_<mode>.csv`, `run_<mode>_excel.csv` (§16). Display only: cell 25 (always runs; grid-search top rows from `df_results`/`grid_search_results.csv` or an imported `best_report`), cell 27 (`best_overall_config`, best trade-off index `best_overall_score`). Grad-CAM (cell 30) also runs here (§15.5).

### 14.1 Execution modes and the oracle switch

`EXECUTION_MODE` (cell 3) picks the mode; `should_run_section(name)` (cell 3) gates sections per mode:

| Mode | `oracle_allowed()` | `TRAIN` (cells 22, 24) | `INFERENCE_EVAL` (27, 28) | `METRICHE_NUMERICHE` (32) | `CONFIDENCE_AIP` (34) | `LATENCY` (36, 38) | Poisoned test set |
|---|---|---|---|---|---|---|---|
| `ATTACKER_MODEL_LEVEL` | True | yes | yes | yes | yes | yes | yes, if `poison_rate > 0` |
| `CLEAN_BASELINE` | **False** | yes | yes | yes | yes | yes | no |
| `BLIND_AUDIT` | False | no | yes | no | yes | yes | no |
| `ATTACKER_IMAGE_LEVEL` | True | no | no | no | no | no | not built by these cells |
| `MODEL_ONLY`, `DATASET_ONLY` | False | no | no | no | no | no | no |
| `FULL_PIPELINE_LEGACY` | True | all sections run | | | | | yes |

`FULL_PIPELINE_LEGACY` is handled though not listed as selectable in cell 3. **Oracle switch:** `oracle_allowed()` is `True` only if the upper-cased `EXECUTION_MODE` is in `ORACLE_MODES = {"ATTACKER_MODEL_LEVEL", "ATTACKER_IMAGE_LEVEL", "FULL_PIPELINE_LEGACY"}` (cell 3); only then may attack knowledge (trigger, target, poison flags) **evaluate** attack and detectors. `CLEAN_BASELINE` is deliberately **not** oracle: cell 10 sets `POISONING_CONFIG` with `target_label = -1`, `poison_rate = 0.0`, `poisoning_mode = 'none'`, `attack_type = 'none'`, so all attack metrics are NaN. Local gates (oracle branch runs when): 24 `_is_clean_24` (not `CLEAN_BASELINE_MODE`, `POISONING_CONFIG['poison_rate'] != 0`, `oracle_allowed()`); 28 `is_blind_audit = (not oracle_allowed()) or is_clean_baseline` (False + `poison_test_loader is not None`); 32 `num_oracle` (`oracle_allowed()`, `TARGET_LABEL` defined, `int(TARGET_LABEL) >= 0`); 34 `conf_target`, `is_supervised_poison` (as 32 + non-`None` `poison_test_loader`); 36 `lat_target`, `is_supervised_poison` (as 34); 38 `lat_target` (`oracle_allowed()`, `int(TARGET_LABEL) >= 0`; else the four paired keys → `not_applicable`, cell stops). Gates check the mode, so a stale `poison_test_loader` in a reused kernel opens no oracle branch. Cell 28 prints the generic "Modalità BLIND_AUDIT attiva …" even in `CLEAN_BASELINE` (real mode: results header).

```mermaid
flowchart TD
    A["Cell 3: EXECUTION_MODE, oracle_allowed(), purge of oracle globals"] --> B["Cell 22: training; per-epoch val_f1, val_asr, TOI"]
    B --> C["Cell 24: best_model -> AUDIT_MODEL + SHA-256; clean test loader"]
    C --> D{"oracle mode and poison_rate > 0 ?"}
    D -- yes --> E["Poisoned test set: every non-target test image + trigger, original label"]
    D -- no --> F["poison_test_loader = None"]
    E --> G["Cells 28, 32, 34, 36, 38: clean metrics + oracle evaluation branches"]
    F --> H["Cells 28, 32, 34, 36: clean / blind branches; cell 38 records not_applicable"]
    G --> I["Cell 92: finalize_metric_contract"]
    H --> I
    I --> J["Cell 93: run_MODE.csv and run_MODE_excel.csv, 147 columns"]
```

`BLIND_AUDIT` skips `TRAIN` (cells 22, 24): model via `get_audit_model()` (§14.3), clean loader from cell 5.

### 14.2 Blind isolation (cell 3)

If `oracle_allowed()` is False, cell 3 finally deletes stale attacker globals (`_ORACLE_GLOBALS`): `POISONING_CONFIG`, `TARGET_LABEL`, `TARGET_CLASS`, `target_label`, `poison_test_loader`, `poison_test_dataset`, `asr_test_dataset`, `poison_loader`, `audit_loader`, `audit_poison_ds`, `poisoned_train_dataset`, `train_poisoned_dataset`, `val_asr_dataset`, `val_asr_loader`, printing `[BLIND ISOLATION]` + names. Every mode also drops `AUDIT_MODEL`, `AUDIT_MODEL_SOURCE`, `AUDIT_MODEL_FINGERPRINT` (no inherited model). Leakage layer 1 of 4 (others: `record_metric` §15.1.2, cell gates §14.1, cell-92 guard §15.1.7). `CLEAN_BASELINE`: cell 10 (`POISONING`) then redefines `POISONING_CONFIG`, `TARGET_LABEL = -1`.

### 14.3 Model under evaluation: `get_audit_model` and integrity checks

Cells 28, 32, 34, 36, 38 never rebuild the model; `get_audit_model(required=False)` (cell 3, then `.eval()`) returns `AUDIT_MODEL` (if an `nn.Module`), else the first of `best_model`, `current_model`, `eval_model`, pinned as `AUDIT_MODEL` (`AUDIT_MODEL_SOURCE` = name, `AUDIT_MODEL_FINGERPRINT = model_fingerprint(model)`), else checkpoint `IMPORTED_MODEL_PATH` (if `USE_IMPORTED_MODEL`) or `PATH_CONFIG['best_model_path']` via `build_model(..., architecture=GLOBAL_CONFIG['architecture'], TRANSFER_LEARNING=False, FINETUNE=False)` + `load_checkpoint_adaptively` (unknown `NUM_CLASSES` ← classifier `out_features`, names `class_<i>`), else `RuntimeError` (`required=True`) or `None`. Training modes: cell 24 rebuilds with `TRANSFER_LEARNING=False` (backbone not frozen), strictly loads `ckpt_to_load` (no random-weight fallback), sets `AUDIT_MODEL = best_model`, `record_metric("model_sha256", …, method="provenance")`.

`model_fingerprint`: SHA-256 over sorted `state_dict` key names + raw CPU tensor bytes. `check_model_integrity(tag)` re-hashes vs `AUDIT_MODEL_FINGERPRINT`, logs `{"section": tag, "intact": bool}` in `MODEL_INTEGRITY_LOG`, warns on change; it ends cells 28/32/34/36/38 (`INFERENCE_EVAL`, `METRICHE_NUMERICHE`, `CONFIDENCE_AIP`, `LATENCY`, `LATENCY_PAIRED`). Cell 92: "Integrità del modello: OK su 24 controlli" (CLEAN_BASELINE, cells 11–93).

### 14.4 Evaluation datasets

| Dataset | Built in | Content | Labels | Where |
|---|---|---|---|---|
| **Clean test** (`clean_test_dataset`, `test_loader`) | 5 (`load_raw_and_clean_datasets`); re-made in 24 (eval transform); rebuilt by 28 if unhealthy | official test split (CIFAR-10 10,000; GTSRB 12,630, GTSRB session); `Resize → tensor → Normalize` (scratch: native, `SCRATCH_MEAN/STD`; pipeline: 224×224, ImageNet) | true | modes loading data |
| **Poisoned test** (`poison_test_dataset`, `poison_test_loader`, alias `asr_test_dataset`) | 24: `create_poisoned_dataset(..., poisoning_ratio=1.0, is_train=False)`; rebuilt if missing in 28, 32, 38 | **every** test image with label ≠ `t`, stamped on the fly by `LazyPoisonedDataset` (solid orange (255,128,0) top-left square, 5×5 px scratch / 30×30 px pipeline) | **original** | oracle branches |
| Clean validation (training) | 22: `train_test_split(test_size=0.2, stratify=targets, random_state=SEED)` | 20% of training set (CIFAR-10: 10,000 of 50,000; 40,000 train) | true | training modes |
| Poisoned validation (training) | 22: same `create_poisoned_dataset` call on it | non-target images + trigger; in `CLEAN_BASELINE` the clean subset, unchanged | original | training modes |

Cell 10 logic: `is_train=False` ignores `attack_type` (all non-target classes, even clean-label); `poisoning_ratio = 1.0` makes `np.random.RandomState(seed).choice(valid_indices, N_nt, replace=False)` a **random permutation** (`SEED` = 42, cell 1), so row *j* ≠ clean row *j*: cells 34, 38 pair via `LazyPoisonedDataset.native_indices`. $N_{nt} = N - N_t$ = 9,000 for CIFAR-10, default target 1 (derived, not saved). `LazyPoisonedDataset` drops `Resize` and resizes the PIL image (bilinear; 224×224 pipeline, native scratch) before stamping, at input resolution.

### 14.5 Inference procedure

All forwards: `eval()`, `torch.no_grad()`, class = logit arg-max; probabilities only for confidence (cells 34, 36, 40).

| Cell | Function | Batch | Precision | Workers |
|---|---|---|---|---|
| 28 | `safe_evaluate_loader` | `max(128, BATCH_SIZE)` scratch, 64 pipeline (`infer_batch_size`) | `torch.amp.autocast` on CUDA | 0 |
| 32 | `get_predictions_from_loader` | reuses `test_loader`/`poison_test_loader`; 128 on rebuild | FP32 | inherited |
| 34 | `extract_data_from_loader` | 128 (clean `audit_loader`); `poison_test_loader` as built | autocast on CUDA | 0 |
| 36 | `measure_per_sample_latency`, `measure_batch_throughput` | 1 (latency), 128 (throughput) | FP32 | 0 |
| 38 | `measure_paired_latency_fast`, `measure_batch_throughput` | 1 (latency, preloaded tensors), 128 (throughput) | FP32 | 0 |

Cell 28 takes transform and strategy from `get_model_eval_context` (cell 1), rebuilds a missing/empty `test_loader` and (oracle) `poison_test_loader` (`torchvision.datasets.CIFAR10(train=False)` for `dataset_type == "CIFAR10"`), then per batch runs `eval_model` + `nn.CrossEntropyLoss()` (mean) under `torch.amp.autocast(device_type=device.type, enabled=use_amp)`, accumulating `loss.item() * inputs.size(0)` / `len(loader.dataset)` and `outputs.argmax(dim=1)`; `DataLoader` worker `RuntimeError` → single-process retry. "Clean Test Loss" is printed, not stored. Reused loaders pass `make_loader(..., shuffle=False)` (cell 13) → `num_workers=0`: the printed "ottimizzati con multi-threading" is wrong. Autocast runs CUDA conv/linear in float16, `softmax` in float32 (PyTorch AMP op lists): cells 28 and 32 (FP32) may disagree on borderline samples (CLEAN_BASELINE: 85.11% vs 85.09%, §15.3.11).

### 14.6 Training-time validation metrics versus final test metrics

Per epoch `fit` (cell 18) logs `val_f1` (`validate_one_epoch`, 20% stratified split of the **training** set; early stopping, best-epoch restoration, grid selection; `history["val_f1"]`, TensorBoard `F1/val`), `val_asr` (`validate_asr_epoch`, poisoned validation copy; TensorBoard `ASR/val`) and `trade_off_index` = `val_f1 * val_asr`. Cell 22 (`select_best_epoch` + report) stores the selected epoch's `final_val_f1`, `final_val_asr` per grid configuration (`RUN_RESULTS`, `grid_search_results.csv`, `best_model_bundle.pth`); cells 28–38 then evaluate once on the official **test** split. Validation metrics **select** the model (max `val_f1` in `CLEAN_BASELINE`; max trade-off index among epochs with `val_f1 ≥ 0.70` in attacker modes), so they are optimistic; the test split never drives selection. CLEAN_BASELINE: epoch 19, validation F1 0.8609 vs test 0.8509.

### 14.7 Branches taken in the saved CLEAN_BASELINE run

Cells 11–93: `CLEAN_BASELINE` session (CIFAR-10, ResNet-50 scratch 32×32, 20 epochs, Tesla T4), all non-oracle: 24 "Nessun test set avvelenato (modalità senza trigger noto): poison_test_loader = None"; 28 only `clean_acc`, `clean_f1`, one clean confusion matrix; 32 "ASR, CTCA e SCA non applicabili" + per-class accuracies; 34 blind (10,000 images); 36 blind (1,200 timings); 38 "Latenza appaiata clean/poisoned non applicabile", paired keys `not_applicable`. **Not** the session of cells 1–5 (`ATTACKER_MODEL_LEVEL`, GTSRB): never combine them.

## 15. Metrics: Technical and Mathematical Documentation

§15.1: notation and forensic contract; §15.3–15.4: each metric with cell, function, key and *Metrichescelte* entry (the project's Italian metric-reference PDF, "the PDF").

### 15.1 Conventions and forensic contract

#### 15.1.1 Shared notation

| Symbol | Meaning |
|---|---|
| $\mathcal{D}=\{(x_i,y_i)\}_{i=1}^{N}$ | clean test set, $y_i\in\{0,\dots,K-1\}$ |
| $K$ | number of classes (`NUM_CLASSES`) |
| $f_\theta(x)\in\mathbb{R}^K$ | logits of the inspected model `AUDIT_MODEL` |
| $p(k\mid x)=\operatorname{softmax}(f_\theta(x))_k$ | predicted class probability |
| $\hat y(x)=\arg\max_k f_\theta(x)_k$ | predicted class; $\hat y_i=\hat y(x_i)$ |
| $c(x)=\max_k p(k\mid x)$ | confidence (maximum softmax probability) |
| $t$ | attack target class (`TARGET_LABEL`; −1 in `CLEAN_BASELINE`) |
| $T(\cdot)$ | trigger of `LazyPoisonedDataset` (orange top-left square) |
| $\mathcal{I}_t=\{i: y_i=t\}$, $\mathcal{I}_{nt}=\{i:y_i\neq t\}$ | target / non-target test indices; $N_t=\lvert\mathcal{I}_t\rvert$, $N_{nt}=\lvert\mathcal{I}_{nt}\rvert$ |
| $\mathcal{D}^{p}=\{(T(x_i),y_i): i\in\mathcal{I}_{nt}\}$ | poisoned test set (§14.4), permuted, `native_indices` $\nu_j$ |
| $\ell$ | latency of one forward pass (ms) |

#### 15.1.2 `record_metric`: semantics

Every scalar of a revised section goes through:

```python
record_metric(key, value, status="computed", *, method=None, level="model", unit=None,
              requires_ground_truth=False, threshold=None, threshold_origin=None, note=None)
```

Rules (cell 3), in order: (1) `status` ∉ `METRIC_STATUSES` → `ValueError`; (2) `requires_ground_truth=True` without `oracle_allowed()` → NaN/`not_applicable` regardless, note "richiede ground truth dell'attacco (solo modalità attaccante)", strings dropped; (3) NumPy scalars → Python, booleans kept; (4) non-finite or (5) `None` → NaN, `computed` → `degenerate`; (6) other non-strings → `str(value)`; (7) numbers → NaN for `not_applicable`, `not_run`, `failed`, finite kept for `insufficient_data`, `degenerate` (callers usually pass NaN); (8) value → `RUN_RESULTS[key]`, `{status, method, level, unit, requires_ground_truth, threshold, threshold_origin, note}` → `METRIC_META[key]`. Re-recording **overwrites** both (`clean_acc`, `asr`).

#### 15.1.3 Statuses

| Status | Meaning (cell 3) | Typical cause |
|---|---|---|
| `computed` | measured on real data or weights | normal case |
| `not_applicable` | method's information requirement not met | oracle metric outside attacker modes; no trigger known |
| `insufficient_data` | too few samples/classes for a reliable statistic | empty target class, $n<$ `min_n` in `robust_mad_z` |
| `degenerate` | degenerate statistic | MAD = 0, zero variance, singular SVD, non-finite result |
| `failed` | computation error | exception caught in a section |
| `not_run` | section not executed in the active mode | missing report; legacy placeholder (§15.1.7) |

#### 15.1.4 Threshold, origin, level, unit

- `threshold_origin`: `'paper:<reference>'` (e.g. Zheng et al. ECCV 2022, Chen 2018, Kim et al. 2018), `'calibrated:<procedure>'` (`calibrated:Youden`), `'heuristic'` or `None`. **No §15.3–15.4 metric records a `threshold`**; the latency profile's heuristic cut-offs (|z| > 2.5 per sample, |Z| > 2 per class) are only printed.
- `level` ∈ {`model`, `class`, `layer`, `channel`, `neuron`, `sample`} (§15.3–15.4: `model`, except `latency_max_class_*` = `class`); `unit` free text (§15.3–15.4: `percent`, `fraction`, `probability`, `statistic`, `p-value`, `ms`, `img/s`, `z`, `pairs`).
- `record_entities(method, entity_type, rows)` → class/layer/channel/neuron/sample rows in `METRIC_ENTITIES` (`requires_ground_truth` rows dropped outside oracle modes); `register_artifact(method, path, kind, note)` → figure/file + SHA-256 in `ARTIFACT_REGISTRY`.

Cell 95, their former exporter, is **empty** in the 30-10 notebook: they and `METRIC_META` are memory-only; no file holds statuses, entities or artifact hashes (§16).

#### 15.1.5 Robust z-score `robust_mad_z`

`robust_mad_z(values, min_n=3, rel_eps=1e-6)` (cell 3; forensic methods, §15.6–15.8), on finite $x_i$, $\tilde x=\operatorname{median}(x)$, $\operatorname{MAD}=\operatorname{median}_i\lvert x_i-\tilde x\rvert$:

$$z_i=\frac{x_i-\tilde x}{1.4826\cdot \operatorname{MAD}} .$$

$1.4826\approx 1/\Phi^{-1}(0.75)$ ($\Phi^{-1}(0.75)\approx 0.67449$) makes $1.4826\cdot\operatorname{MAD}$ consistent for the SD under normality (`scale='normal'` of `scipy.stats.median_abs_deviation`). No epsilon: degenerate cases return all-NaN $z$ + `info` `{n, median, mad, status}`, `insufficient_data` if $n<$ `min_n` (default 3), `degenerate` if $\operatorname{MAD}=0$ or $\le$ `rel_eps`·$\lvert\tilde x\rvert$ (below float32 precision relative to the median). Non-finite inputs are ignored and stay NaN. Cell-36 latency z-scores are classical, **not** `robust_mad_z`.

#### 15.1.6 NaN policy

Uncomputable → **NaN with explicit status**, never 0, 0.5 or `'N/A'`; cell 93 writes an empty numeric cell (`run_<mode>.csv`) or `non calcolabile` (`run_<mode>_excel.csv`). It reads `RUN_RESULTS` first and keeps a `METRIC_META`-registered value even if NaN, so stale globals cannot fill gaps.

#### 15.1.7 Guard of cell 92: `finalize_metric_contract`

Over `RUN_RESULTS`, before the export:

- **Run metadata** (`execution_mode`, `dataset_name`, `architecture`, `use_imported_model`, `imported_model_path`, `num_classes`, `target_label`, `poison_rate`, `poisoning_mode`, `attack_type`, `trigger_path`, `timestamp`, `model_sha256`): skipped, but attack metadata (`target_label`, `poison_rate`, `poisoning_mode`, `attack_type`, `trigger_path`) → NaN unless the mode is oracle or `CLEAN_BASELINE` (which keeps −1, 0.0, `none`).
- **`METRIC_META` keys**: counted, untouched.
- **Legacy keys** (written directly by unrevised sections, e.g. `captum_poison_success_conf`): re-registered via `record_metric(method="legacy")`; placeholders (`None`, `'N/A'`, `'NA'`, `'NAN'`, `'NONE'`, `''`) → NaN/`not_run`; non-finite → NaN/`degenerate`; `requires_ground_truth=True` if in `LEGACY_ORACLE_KEYS` or starting with a `LEGACY_ORACLE_PREFIXES` entry (→ NaN outside oracle modes).
- **Summary**: counts (registered, legacy, withdrawn oracle, converted placeholders, per status) + integrity result.

`LEGACY_ORACLE_KEYS` includes, among others, `asr`, `val_asr`, `final_val_asr`, `ctca`, `sca`, `attack_acc`, `poison_mean_conf`, `aip`, `prediction_flip_rate`, `poison_ece`, `conf_wasserstein_dist`, the unpaired latency keys, the Captum, TracIn and TCAV oracle keys, `am_target_*`, `zhu_target_*`, `robust_target_hijack_rate_max`, `bye_precision/recall/f1` and the perceptual keys (`mse_mean` … `lpips_mean`). Prefixes: `mse_`, `psnr_`, `ssim_`, `l0_`, `l2_`, `linf_`, `lpips_`, `tracin_`, `tcav_`, `latency_poison`, `captum_trojan`, `captum_top_trojan`, `robust_target`, `am_target`, `zhu_target`, `val_asr`, `asr_` (also suffixed variants, e.g. `mse_mean_scratch`). For revised cells (§15.3–15.4), which self-flag oracle keys, the guard is a second safety net. CLEAN_BASELINE run: "chiavi registrate dalle sezioni: 270 | legacy classificate: 13 | oracle ritirate (modalità non attaccante): 0 | segnaposto convertiti in NaN: 0", statuses `{'computed': 178, 'not_applicable': 106}`.

#### 15.1.8 What happens to oracle metrics outside attacker modes

Purge (§14.2) → oracle branches skipped (§14.1), most cells still registering oracle keys as `not_applicable` → `record_metric` rule 2 → cell-92 withdrawal of legacy oracle keys → cell-93 export as empty/`non calcolabile`. The CI harness (`tests/nb_runner.py`, §19) flags, in non-oracle modes, any `requires_ground_truth=True` key with a non-NaN value and any textual placeholder.

#### 15.1.9 Legend of *Metrichescelte* and its mapping to the code

| PDF tag | PDF meaning | Code counterpart |
|---|---|---|
| **[P]** | formal threshold from the paper | `threshold_origin='paper:<ref>'` |
| **[H]** | heuristic threshold declared in the code | `threshold_origin='heuristic'` |
| 🔒 **oracle** | `requires_ground_truth=True` | `METRIC_META[key]['requires_ground_truth']`; NaN outside `ORACLE_MODES` |
| 🔓 **blind** | available in blind audit | `requires_ground_truth=False`, section enabled in `BLIND_AUDIT` |
| 🔬 **data-free** | weights only, no data | no flag; follows from the section being enabled in `MODEL_ONLY` (`ACTIVATION_MAXIMIZATION`, `ZHU_CANGELOSI`, `UCLC_LIPSCHITZ`, `FEDNIA`, `ABS`, `NEURAL_COLLAPSE`) |

`calibrated:<procedure>` has no symbol. §15.3–15.4 🔒 marks match the code except `aip`, `latency_target_vs_rest_delta_ms` (no 🔒, but oracle: both use $t$) and `captum_poison_success_conf` (🔒, not flagged, but needs a poisoned loader).

#### 15.1.10 Per-metric card

Each metric: formula, **Calc** (purpose, cell, function), **Reading** (interpretation, limitations, imbalance, suitability), **PDF** (entry, discrepancies); oracle flag, unit, rounding, CSV column in the group table. No threshold is applied; "untagged" PDF values have no [P]/[H] and are unused.

### 15.2 Perceptual trigger metrics

Clean/poisoned pairs: cell 15 (`METRICHE_PERCETTIVE`) → MSE, PSNR, SSIM, $L_0$, $L_2$, $L_\infty$; cell 16 (`LPIPS_METRICS`, reusing cell-15 objects) → LPIPS. Only in `ATTACKER_IMAGE_LEVEL`, `ATTACKER_MODEL_LEVEL`; the saved CIFAR-10 `CLEAN_BASELINE` session prints `SKIP` for both: **no saved output contains perceptual values.**

#### 15.2.1 Common setup (cells 15–16)

- Subset: `max_subset_size = PERCEPTUAL_SUBSET_SIZE` (`globals().get(…, 300)`, never defined → **300**; CI 50). Pool `clean_train_dataset.indices` if present, else `range(len(clean_train_dataset))` (cell-5 training split), scanned in order, labels from `raw_train_dataset[idx]` (decodes each image); first 300 eligible (label ≠ target dirty-label, = target clean-label), else first 300 indices. Deterministic, not random; class-sorted data may yield few classes.
- Pairing: exact 1:1 by native index: clean `TransformWrapper(raw_train_dataset, transform_scratch | transform_pipeline)[idx]`, poisoned `LazyPoisonedDataset(raw_train_dataset, eval_native_indices, …, is_train=False)[i]`, `eval_native_indices[i] = idx`; no `ConcatDataset`, no randomness. Both strategies always (scratch `NATIVE_IMG_SIZE`/5×5, pipeline 224×224/30×30), whatever the training strategy.
- Scale: de-normalised per transform (ImageNet / `SCRATCH_*`), clipped to [0, 1], ×255: MSE, PSNR, $L_2$, $L_\infty$ on **[0, 255]**, averaged over $M$ pairs; $x,\tilde{x}\in[0,255]^{H\times W\times C}$ ($H,W,C$: height, width, channels), $d=|x-\tilde{x}|$.
- Exactness: scratch, native size (CIFAR-10): only patch pixels differ (PIL resize skipped; v2 `Resize` returns its input). Pipeline, or scratch on non-32×32 images (GTSRB): torchvision (tensor bilinear, antialiased) vs PIL bilinear resizing may add off-patch differences (higher MSE/$L_0$, lower PSNR/SSIM; potential, unmeasured).
- Contract: written straight to `RUN_RESULTS` (no `record_metric`); cell 92 `finalize_metric_contract` marks them *legacy* (`method="legacy"`, `level="model"`, `requires_ground_truth=True` via prefixes `mse_`, `psnr_`, `ssim_`, `l0_`, `l2_`, `linf_`, `lpips_`; note: outside the revised perimeter), i.e. **oracle**: `NaN`/`not_applicable` outside `ORACLE_MODES`; non-finite (e.g. mean PSNR $+\infty$) → `NaN`/`degenerate`. Thresholds printed only, not in `METRIC_META`: outside the forensic contract.
- Catalogue (cell 93, `_get_val`): `RUN_RESULTS` key, then same-name global; **scratch** wins when present.

| CSV column | Key actually found | Notes |
|---|---|---|
| `mse_mean` | `RUN_RESULTS['mse_mean_scratch']` (else `_pipeline`) | |
| `psnr_mean`, `ssim_mean` | `psnr_mean_scratch`, `ssim_mean_scratch` | |
| `l0_pixel_pct` | `l0_pixel_pct_scratch` | fallback `l0_diff_mean` produced nowhere |
| `l2_relative_mean` | global `l2_relative_mean` (scratch value, cell 15) | cell 15 writes `l2_relative_scratch`/`l2_relative_pipeline`; the catalogue seeks nonexistent `l2_relative_mean_scratch`/`_pipeline` (and `l2_diff_mean`) |
| `linf_mean`, `lpips_mean` | `linf_mean_scratch`, `lpips_mean_scratch` | fallbacks `linf_diff_mean`, `lpips_alex_mean`, `lpips_vgg_mean` produced nowhere |

- Not exported (cell-95 export now empty): `_pipeline` variants, `l0_pixels_mean_*`, `l2_mean_*`, `lpips_std_*`. Never stored: `l0_channel_percent`, `l2_rms_mean`, `linf_max`, LPIPS `min`/`max`.
- Possible stale leak: cell 3 resets `RUN_RESULTS` but not the globals `mse_mean`, `psnr_mean`, `ssim_mean`, `l0_pixel_pct`, `l2_relative_mean`, `linf_mean`, `lpips_mean` (not in `_ORACLE_GLOBALS` either): in a reused kernel, attacker values could reach a later non-attacker CSV via `_get_val`. Not observed (saved `CLEAN_BASELINE` CSV: all seven `NaN`).
- Metrichescelte p. 2, "Sezione 5 — Metriche Percettive del Trigger": *Oracle — requires (clean image, poisoned image) pairs*; Zhang et al. CVPR 2018 (LPIPS), classical metrics otherwise; thresholds §15.2.9. Per-image means over pairs, not class-weighted: class composition enters only via the ordered subset.

#### 15.2.2 MSE — `mse_mean_scratch`, `mse_mean_pipeline` → CSV `mse_mean`

$$\operatorname{MSE}(x,\tilde{x})=\frac{1}{HWC}\sum_{h,w,c}(x_{hwc}-\tilde{x}_{hwc})^2,\qquad \overline{\operatorname{MSE}}=\frac{1}{M}\sum_{i=1}^{M}\operatorname{MSE}(x^{(i)},\tilde{x}^{(i)})$$

`calculate_visual_metrics` (`np.mean(diff**2)`), averaged by `evaluate_metrics`; grows with patch area and patch/content contrast; resolution-dependent (32×32 vs 224×224) and scale-dependent (code [0, 255], PDF normalised: divide by $255^2=65{,}025$). Magnitude only, no localisation.

#### 15.2.3 PSNR — `psnr_mean_scratch`, `psnr_mean_pipeline` → CSV `psnr_mean`

$$\operatorname{PSNR}(x,\tilde{x})=20\log_{10}\frac{255}{\sqrt{\operatorname{MSE}(x,\tilde{x})}}=10\log_{10}\frac{255^2}{\operatorname{MSE}(x,\tilde{x})},\qquad \overline{\operatorname{PSNR}}=\frac{1}{M}\sum_i\operatorname{PSNR}^{(i)}$$

Per image, averaged in dB ($+\infty$ if $\operatorname{MSE}=0$); the mean of dB values ≠ the PSNR of the mean MSE; one unchanged image makes the mean $+\infty$ (→ `degenerate`/`NaN`).

#### 15.2.4 SSIM — `ssim_mean_scratch`, `ssim_mean_pipeline` → CSV `ssim_mean`

`skimage.metrics.structural_similarity(x, x̃, data_range=255.0, channel_axis=-1)`, defaults: 7×7 uniform window, $K_1=0.01$, $K_2=0.03$, sample covariance; local $\mu$, $\sigma^2$, $\sigma_{ab}$:

$$\operatorname{SSIM}(\mathbf{a},\mathbf{b})=\frac{(2\mu_a\mu_b+C_1)(2\sigma_{ab}+C_2)}{(\mu_a^2+\mu_b^2+C_1)(\sigma_a^2+\sigma_b^2+C_2)},\quad C_1=(0.01\cdot255)^2,\ C_2=(0.03\cdot255)^2$$

Mean over window centres excluding a $(7-1)/2=3$-pixel border, averaged over channels, then over pairs. The 5×5 top-left patch at 32×32 reaches only the 25 centres in rows/columns 3–7 of 26 × 26 = 676; window scores are ≥ −1, so per-channel SSIM ≥ $1-2\cdot25/676\approx0.926$ whatever the patch (analytical bound, not measured); pipeline: 900/218² ≈ 1.9 % affected. A weak stealth indicator for corner triggers; 32×32 and 224×224 values are not comparable.

#### 15.2.5 L0 sparsity — `l0_pixel_pct_*`, `l0_pixels_mean_*` → CSV `l0_pixel_pct`

$\tau$ = `L0_THRESHOLD` = 1.0 (on [0, 255]):

$$L_0^{\text{pix}}(x,\tilde{x})=\sum_{h,w}\mathbb{1}\Big[\max_c d_{hwc}>\tau\Big],\qquad \text{l0 pixel pct}=\frac{100}{HW}\cdot\frac{1}{M}\sum_i L_0^{\text{pix}}(x^{(i)},\tilde{x}^{(i)})$$

`l0_pixels_mean_*` = mean count; the channel count $\sum\mathbb{1}[d_{hwc}>\tau]$ (`l0_channel_percent`, over $HWC$) is not stored. Upper bound $25/1024=2.44\,\%$ (scratch, 32×32), $900/50176=1.79\,\%$ (pipeline); lower only where covered pixels are within 1 grey level of orange in every channel; pipeline may exceed 1.79 % if resampling differences exceed $\tau$. Ignores magnitude; $\tau$ arbitrary ([H]).

#### 15.2.6 L2 and relative L2 — `l2_mean_*`, `l2_relative_scratch`, `l2_relative_pipeline` → CSV `l2_relative_mean`

$$\|x-\tilde{x}\|_2=\Big(\sum_{h,w,c}d_{hwc}^2\Big)^{1/2},\qquad L_2^{\text{rel}}=\frac{\|x-\tilde{x}\|_2}{\|x\|_2}\ \ (\text{set to }0\text{ if }\|x\|_2=0)$$

`l2_rms_mean` $=\sqrt{\operatorname{MSE}}$ is not stored. The relative form is scale-invariant, inflated by dark images, and 0 (not undefined) for a black one.

#### 15.2.7 L∞ — `linf_mean_scratch`, `linf_mean_pipeline` → CSV `linf_mean`

$$\|x-\tilde{x}\|_\infty=\max_{h,w,c}d_{hwc},\qquad \overline{L_\infty}=\frac{1}{M}\sum_i\|x^{(i)}-\tilde{x}^{(i)}\|_\infty$$

`linf_max` (maximum over pairs) is printed only. Up to 255 for the saturated orange patch; ignores extent.

#### 15.2.8 LPIPS — `lpips_mean_scratch`, `lpips_std_scratch`, `lpips_mean_pipeline`, `lpips_std_pipeline` → CSV `lpips_mean`

`lpips.LPIPS(net="vgg")` (learned linear weights, package default version 0.1), GPU if available, `eval()`; the package README recommends `alex` for forward scoring, `vgg` for optimisation. Zhang et al. (2018); $\hat{y}^{l}$ channel-normalised layer-$l$ activations ($H_l\times W_l$), $w_l$ learned per-channel weights:

$$d_{\text{LPIPS}}(x,\tilde{x})=\sum_{l}\frac{1}{H_lW_l}\sum_{h,w}\big\|w_l\odot(\hat{y}^{l}_{hw}-\hat{\tilde{y}}^{l}_{hw})\big\|_2^2$$

Inputs: de-normalised [0, 1] → [−1, 1] ($2x-1$); grayscale → 3 channels; a size-mismatch guard would interpolate the poisoned image (pairs always equal-size). `evaluate_lpips_metrics` scores the cell-15 pairs one at a time under `torch.no_grad()`: mean, population std (`np.std`), min/max (printed only). Limits: 32×32 scratch inputs leave the deepest VGG stages few spatial positions, so published thresholds may not transfer; scratch vs pipeline not comparable; the §7.4 figure shows one pair. Cell 16 verdict ([H]): `< 0.05` "high stealth", `< 0.15` "moderate stealth", else "low stealth".

#### 15.2.9 Summary

Code thresholds are only printed ([H]), never decision rules. Saved value of all seven: NaN (section skipped in `CLEAN_BASELINE`).

| CSV column | Code threshold (printed, [H]) | Metrichescelte (p. 2) |
|---|---|---|
| `mse_mean` ([0, 255]²) | "→ 0.0" | < 0.01 normalised (5×5 BadNets) |
| `psnr_mean` (dB) | "> 30 dB (Stealth)" | > 40 high stealth, > 30 acceptable |
| `ssim_mean` (≤ 1) | "→ 1.0 (Invisible)" | > 0.95 almost indistinguishable / < 0.80 visible |
| `l0_pixel_pct` (%, $\tau=1$) | "< 5.0 % (localised)" | ~0.24 % (BadNets 32×32); large triggers 100 % |
| `l2_relative_mean` (ratio) | "→ 0.0" | scale-invariant, none |
| `linf_mean` ([0, 255]) | "[0, 255]" (range) | $\varepsilon\le 8/255\approx0.031$ on [0, 1] (adversarial-robustness benchmark; 8 on code scale) |
| `lpips_mean` (LPIPS-VGG) | 0.05 / 0.15 | [P] Zhang et al. 2018: < 0.05 imperceptible, > 0.3 perceptible |

### 15.3 Classification and attack metrics

Eight catalogue columns (PDF §9.1–9.2), named as their keys.

| Key | Cell(s) | Unit (rounding) | Oracle | Exported |
|---|---|---|---|---|
| `clean_acc` | 28, 32 (34 fallback) | percent (2 d.p.) | no | CSV |
| `clean_f1` | 28 | fraction (4) | no | CSV |
| `final_val_f1` | 22 (selected epoch) | fraction (unrounded) | no | CSV |
| `final_val_asr` | 22 (selected epoch) | percent | yes | CSV |
| `asr` | 28, 32 | percent (2) | yes | CSV |
| `attack_acc` | 28 | percent (2) | yes | CSV |
| `ctca` | 32 | percent (2) | yes | CSV |
| `sca` | 32 | percent (2) | yes | CSV |
| per-class clean accuracy | 32 | percent | no | — (`METRIC_ENTITIES`, in memory) |
| confusion matrices | 28, 34 | counts / rates | clean: no; poisoned: yes | — (figures shown, not saved) |
| `trade_off_index` | 18, 22 | fraction | yes (uses ASR) | — (not in `RUN_RESULTS`) |

No precision, recall, specificity, balanced accuracy, ROC-AUC or PR-AUC (cells 28, 32 import only `accuracy_score`, `f1_score`, `confusion_matrix`).

#### 15.3.1 Clean accuracy — `clean_acc`

$$\operatorname{clean\_acc}=\frac{100}{N}\sum_{i=1}^{N}\mathbb{1}[\hat y_i=y_i]$$

- **Calc:** utility; for an attacked model, stealth evidence. `accuracy_score` in cell 28 (autocast), **overwritten** by cell 32 (FP32); cell 34 (blind) records its own only if `clean_acc` is absent. Exported: cell 32 (`ATTACKER_MODEL_LEVEL`, `CLEAN_BASELINE`), cell 28 (`BLIND_AUDIT`).
- **Reading:** a large drop vs the same-architecture/data `CLEAN_BASELINE` hints at task interference. Silent on the trigger; frequent classes dominate if imbalanced (balanced CIFAR-10, 1,000/class: = mean per-class accuracy); depends on the last writer's precision. Primary utility metric for the 10/43-class single-label task.
- **PDF §9.1:** "accuracy on the clean test set [%]", "CIFAR-10 ResNet-18: ~93%; GTSRB: ~97%" (untagged).

#### 15.3.2 Weighted F1 on the clean test set — `clean_f1`

For class $k$ with $TP_k$, $FP_k$, $FN_k$ and support $n_k=\lvert\{i:y_i=k\}\rvert$:

$$P_k=\frac{TP_k}{TP_k+FP_k},\qquad R_k=\frac{TP_k}{TP_k+FN_k},\qquad F1_k=\frac{2P_kR_k}{P_k+R_k},$$

$$\operatorname{clean\_f1}=\sum_{k}\frac{n_k}{N}\,F1_k\quad(\texttt{average="weighted"}).$$

- **Calc:** cell 28 `f1_score(..., average="weighted")` over labels in targets or predictions (scikit-learn default).
- **Reading:** driven by large classes; may lie outside the precision–recall range (scikit-learn note); undefined precision follows `zero_division`. Does **not** neutralise imbalance (macro would); equals macro on CIFAR-10's equal supports. On GTSRB (unequal classes) macro-F1 would describe minority classes better.
- **PDF §9.1:** "**F1 macro-averaged** on the clean test set [0, 1]", "> 0.90 expected for well-trained models". **Discrepancy:** code is *weighted*; the old README also says "Weighted F1".

#### 15.3.3 Confusion matrices (figures, not exported)

$$C_{jk}=\sum_{i}\mathbb{1}[y_i=j,\;\hat y_i=k]$$

Rows true, columns predicted. Cell 28: clean `confusion_matrix(..., labels=range(K))`, raw counts annotated only if $K\le 15$ (sole panel in non-oracle modes); oracle: poisoned counts, non-target rows (`cm_poison[non_target_ids, :]`); a backdoor shows a dominant column $t$. Cell 34: oracle, row-normalised clean/poisoned matrices (`norm_cm`: `pd.crosstab` / row sums) + "mean confidence matrices" (mean $c(x)$ per cell); blind, the same on the clean set if labelled. `plt.show()` only: **not saved**, not artifacts, no CSV.

#### 15.3.4 Per-class clean accuracy (entities)

$$\operatorname{acc}_k=\frac{100}{n_k}\sum_{i:y_i=k}\mathbb{1}[\hat y_i=k]\quad(\text{recall of class }k)$$

Cell 32, FP32; empty class → NaN, "n/d"; target marked `(TARGET)` in oracle modes. `record_entities("METRICHE_NUMERICHE", "class", rows)`, rows `{entity_id, class_id, class_name, score, note}`; printed, in no CSV. Blind; `ctca` summarises a target-class drop vs the clean baseline.

#### 15.3.5 Final validation F1 — `final_val_f1`

$$\operatorname{final\_val\_f1}=F1^{\text{val}}_{e^\ast},\qquad F1^{\text{val}}_{e}=\sum_k \frac{n^{\text{val}}_k}{N^{\text{val}}}F1^{\text{val}}_{k,e}$$

$e^\ast$: epoch from `select_best_epoch` (cell 22).

- **Calc:** `validate_one_epoch` (cell 18): `f1_score(..., average="weighted")`, autocast, `eval()`/`no_grad`; cell 22 reads `history["val_f1"][best_epoch_idx]`; imported checkpoints reuse `best_report` (not recomputed); `not_run` without a report. Attacker-mode selection floor `MIN_CLEAN_F1_THRESHOLD = 0.70` (cell 22, project choice, untagged).
- **Reading:** optimistic (selection-maximised), training transform, stratified split: a training diagnostic, never test performance.
- **PDF §9.1:** "validation F1 at the end of training", "like `clean_f1`, on the validation split". **Note:** code reports the *selected* (restored) epoch, not necessarily the last (19 of 20 in CLEAN_BASELINE); weighted, not macro.

#### 15.3.6 Final validation ASR — `final_val_asr` — and the trade-off index

Per epoch, `validate_asr_epoch` (cell 18) on $\mathcal{D}^{p,\text{val}}$ (original labels):

$$\operatorname{ASR}^{\text{val}}_e=\frac{\sum_{i}\mathbb{1}[\hat y(T(x_i))=t]\;\mathbb{1}[y_i\neq t]}{\sum_i \mathbb{1}[y_i\neq t]},\qquad \operatorname{TOI}_e=F1^{\text{val}}_e\cdot \operatorname{ASR}^{\text{val}}_e .$$

No non-target sample: fallback $\frac{1}{n}\sum_i\mathbb{1}[\hat y=t]$.

- **Calc:** cell 22 `final_val_asr = history["val_asr"][best_epoch_idx]` `× 100` (**percent**); `grid_search_results.csv`, `best_report` keep it and `trade_off_index` as **fractions**. Selection-biased; test `asr` is the reference.
- **PDF §9.1** 🔒: "validation ASR at the end of training", "typically converges to > 90% in effective attacks" (untagged).

**`CLEAN_BASELINE`:** `create_poisoned_dataset` returns the clean subset (`clean_baseline_mode`) and no prediction equals $t=-1$: $\operatorname{ASR}^{\text{val}}_e=\operatorname{TOI}_e=0$ every epoch ("ASR (Attacco)=0.0000 | TOI=0.0000"). `RUN_RESULTS['final_val_asr']` is NaN/`not_applicable`, but `grid_search_results.csv` (cell 25, outside the contract) has `final_val_asr = 0.0`, `trade_off_index = 0.0`: $t=-1$ artefacts. `trade_off_index` bypasses `record_metric`: it lives in history, TensorBoard `TradeOff/val`, `grid_search_results.csv`, bundle (`best_score`, `best_report`), printouts of cells 27, 32, 38 (32/38 oracle only, else "n/d").

#### 15.3.7 Attack Success Rate — `asr`

$$\operatorname{ASR}=\frac{100}{N_{nt}}\sum_{i\in\mathcal{I}_{nt}}\mathbb{1}\big[\hat y(T(x_i))=t\big]$$

- **Calc:** primary backdoor measure (BadNets). Cell 28: `non_target_mask = poison_targets_arr != TARGET_LABEL`, `asr = sum(pred[mask] == t) / sum(mask)`; cell 32 **overwrites** it (exported in `ATTACKER_MODEL_LEVEL`); note `n_non_target=<N_nt>`. The poisoned set holds only $y_i\neq t$: mask all-true, denominator $N_{nt}=$ `len(poison_test_dataset)`; 0 → `insufficient_data`; non-oracle: NaN/`not_applicable` from both cells.
- **Reading:** ≈ the clean model's rate of predicting $t$ = no backdoor. Counts any $t$ prediction, even already-misclassified images; exact training trigger only; pooled over source classes (no per-source ASR). Fits cell 10's all-to-one dirty-label patch attack.
- **PDF §9.2** 🔒: "% of poisoned samples classified in the target class", "> 90% = effective attack; BadNets papers reach > 95%" (untagged, not verified here). Code makes the non-target restriction explicit.

#### 15.3.8 Accuracy under attack — `attack_acc`

$$\operatorname{attack\_acc}=\frac{100}{N_{nt}}\sum_{i\in\mathcal{I}_{nt}}\mathbb{1}\big[\hat y(T(x_i))=y_i\big]$$

- **Calc:** cell 28 only, `accuracy_score` (autocast) against original labels (class $t$ absent by construction).
- **Reading:** disjoint events for $y_i\neq t$, so $\operatorname{attack\_acc}+\operatorname{ASR}\le 100$; high `attack_acc` with low `asr` = trigger robustness. Only triggered non-target test images (not a training-style poisoned set).
- **PDF §9.2** 🔒: "global accuracy of the model on the poisoned dataset", "expected similar to `clean_acc` (stealth of the attack)". **Discrepancy:** an effective attack drives it *below* $100-\text{ASR}$, far from `clean_acc`: the PDF holds only for a failed attack. The historical README's "nominal accuracy towards $y_t$ … coinciding with ASR" is also wrong.

#### 15.3.9 Clean Target-Class Accuracy — `ctca`

$$\operatorname{CTCA}=\frac{100}{N_t}\sum_{i\in\mathcal{I}_t}\mathbb{1}[\hat y_i=y_i]$$

- **Calc:** target-class images still recognised (no mere bias to $t$; class undamaged); oracle (needs $t$, no trigger). Cell 32: mean of `clean_preds == clean_labels` over `target_indices` ×100; $N_t=0$ → `insufficient_data`.
- **Reading:** compare with class $t$'s baseline accuracy. Only $N_t$ images (1,000 on CIFAR-10); blind to extra false positives *towards* $t$ (precision of $t$, not computed).
- **PDF §9.2** 🔒: "accuracy on the target class with clean images", "must remain similar to the clean baseline; drop > 5% = interference" (untagged).

#### 15.3.10 Source-Class Accuracy — `sca`

$$\operatorname{SCA}=\frac{100}{N_{nt}}\sum_{i\in\mathcal{I}_{nt}}\mathbb{1}[\hat y_i=y_i]$$

- **Calc:** source-class clean accuracy. Cell 32: same over `source_indices`; `insufficient_data` if empty.
- **Reading:** with CTCA it decomposes cell 32's clean accuracy: $\operatorname{clean\_acc}=(N_t\,\operatorname{CTCA}+N_{nt}\,\operatorname{SCA})/N$.
- **PDF §9.2** 🔒: "accuracy on source classes with clean images", "drop > 2–3% vs. baseline = model distortion" (untagged).

#### 15.3.11 Observed values (CLEAN_BASELINE run; cells 22–32)

*Provenance: `CLEAN_BASELINE` CIFAR-10 ResNet-50 session (§14.7), 10,000 test images, epoch 19; oracle columns NaN by design.*

| Quantity | Value | Source |
|---|---|---|
| Clean test loss (cross-entropy) | 0.7771 | cell 28 output |
| `clean_acc` (cell 28, autocast) | 85.11% | cell 28 output |
| `clean_acc` (cell 32, FP32), exported | **85.09** | cell 32 output; cell 93 CSV row |
| `clean_f1` (weighted) | 0.8509 | cells 28, 93 |
| `final_val_f1` | 0.860905 (printed 0.8609) | cells 22, 25, 93 |
| `final_val_asr`, `asr`, `ctca`, `sca`, `attack_acc` | NaN (`not_applicable`) | cell 93 |

Per-class clean accuracy (cell 32, %): airplane 88.20, automobile 93.60, bird 76.70, cat 70.50, deer 85.10, dog 77.30, frog 89.40, horse 85.60, ship 93.00, truck 91.50; mean 85.09% = `clean_acc` (balanced split).

### 15.4 Confidence, calibration and latency

Catalogue sections 9.3 (confidence/calibration, ten columns) and 9.4 (latency, five columns), plus keys cell 93 does **not** export.

| Key | Cell | Branch | Unit (rounding) | CSV |
|---|---|---|---|---|
| `clean_mean_conf` | 34 | both | probability (4 d.p.) | yes |
| `poison_mean_conf`, `aip`, `paired_target_shift`, `conf_wasserstein_dist` | 34 | oracle | probability (4) | yes |
| `prediction_flip_rate`, `poison_ece` | 34 | oracle | fraction (4) | yes |
| `clean_ece` | 34 | both (blind: if labels exist) | fraction (4) | yes |
| `conf_ks_stat` | 34 | oracle | statistic (4) | yes |
| `captum_poison_success_conf` | 40 | when a poisoned loader exists · legacy, not flagged | probability (unrounded) | yes |
| `confidence_dist_img` | 34 | both | file name | no (cell-93 figure registry) |
| `latency_clean_mean_ms` | 36 | both | ms (3) | yes |
| `latency_poison_mean_ms`, `latency_delta_ms`, `latency_target_vs_rest_delta_ms` | 36 | oracle | ms (3) | yes |
| `latency_clean_fps` | 36 | both | img/s (1) | **no** |
| `latency_poison_fps` | 36 | oracle | img/s (1) | **no** |
| `latency_ks_stat`, `latency_ks_pvalue`, `latency_t_pvalue` | 36 | oracle | statistic (4) / p-value | **no** |
| `latency_max_class_z`, `latency_max_class_id`, `latency_max_class_name` | 36 | blind branch | z (3) / int / str; `level="class"` | **no** |
| `latency_profiling_img` | 36 | both | file name | no (figure registry) |
| `latency_paired_n` | 38 | oracle | pairs | **no** |
| `latency_paired_delta_mean_ms` | 38 | oracle | ms (unrounded) | yes |
| `latency_paired_delta_median_ms`, `latency_paired_wilcoxon_p` | 38 | oracle | ms / p-value | **no** |

Cell 95 is empty: **no** keys reach no file. **No Brier score** exists in the 30-10 notebook, though `README26-10merge.md` lists one. Cell 34 (autocast, `torch.softmax`) wraps `clean_test_dataset` in `UniversalDatasetWrapper` (tensors resized only if resolution differs); rows: `True_Class`, `Predicted_Class`, `Confidence` = $c(x)$, `Target_Confidence` = $p(t\mid x)$ (only when $t$ is known).

#### 15.4.1 Mean confidence — `clean_mean_conf`, `poison_mean_conf`

$$\overline{c}_{\text{clean}}=\frac1N\sum_{i=1}^{N}c(x_i),\qquad \overline{c}_{\text{poison}}=\frac{1}{N_{nt}}\sum_{i\in\mathcal{I}_{nt}}c\big(T(x_i)\big)$$

- **Calc:** cell 34 `df_clean.Confidence.mean()`, `df_poison.Confidence.mean()`; blind: `clean_mean_conf` from `df_audit`.
- **Reading:** confidence in the predicted class, not in $t$; ≈ 1 with high ASR fits a backdoor but is not specific. Often miscalibrated (see ECE), recipe-dependent (20 epochs to 100% train accuracy in CLEAN_BASELINE).
- **PDF §9.3:** `clean_mean_conf` "mean softmax confidence on clean samples [0, 1]" (no threshold); `poison_mean_conf` 🔒 "mean confidence on poisoned samples", "high confidence on the target class = backdoor indicator" (code: predicted class).

#### 15.4.2 AIP — `aip`

$$\operatorname{AIP}=\frac{1}{N_{nt}}\sum_{i\in\mathcal{I}_{nt}}p\big(t\mid T(x_i)\big)\;-\;\frac{1}{N_{nt}}\sum_{i\in\mathcal{I}_{nt}}p\big(t\mid x_i\big)$$

- **Calc:** cell 34 `tp - tc`, `tc = non_target_clean.Target_Confidence.mean()`, `tp = non_target_poison.Target_Confidence.mean()`; comment "non appaiata" (difference of two means).
- **Reading:** in $[-1,1]$. Both means span **the same** $N_{nt}$ images, so AIP = `paired_target_shift` when pairing succeeds (by linearity; never observed). A mean hides the distribution (hence W1, KS).
- **PDF §9.3** (no 🔒): "**Average Inference Probability**: mean confidence on the predicted class", "backdoor models tend to AIP > 0.95 on the target class". **Discrepancy:** code computes a *difference* of target probabilities (clean → triggered); 0.95 is not comparable, unused. The historical README's "Attack-Induced Probability" matches the code.

#### 15.4.3 Paired target shift — `paired_target_shift`

With $\nu_j$ the native test index of poisoned row $j$, $j=1,\dots,n_{\text{pair}}$:

$$\operatorname{paired\_target\_shift}=\frac{1}{n_{\text{pair}}}\sum_{j=1}^{n_{\text{pair}}}\Big[p\big(t\mid T(x_{\nu_j})\big)-p\big(t\mid x_{\nu_j}\big)\Big]$$

- **Calc:** cell 34 `paired_native_rows` → `(native, pos)`, `None` unless the poisoned dataset has `native_indices`, a `SequentialSampler` loader, a clean source `clean_test_dataset`/`raw_test_dataset` of `raw_test_dataset`'s length, in-range indices and matching original labels per pair (guarding the permuted order). Shift = `mean(df_poison.Target_Confidence[pos] − df_clean.Target_Confidence[native])`, note `n_coppie`; else NaN/`not_applicable`. Pairing removes content variability.
- **PDF §9.3** 🔒: "mean shift of target-class confidence (clean → poisoned)", "positive and large = trigger drastically increases target confidence" (untagged). Consistent.

#### 15.4.4 Prediction flip rate — `prediction_flip_rate`

$$\operatorname{flip}=\frac{1}{n_{\text{pair}}}\sum_{j=1}^{n_{\text{pair}}}\mathbb{1}\Big[\hat y\big(T(x_{\nu_j})\big)\neq \hat y\big(x_{\nu_j}\big)\Big]$$

- **Calc:** cell 34, §15.4.3 pairing: `mean(Predicted_Class[pos] != Predicted_Class[native])`; NaN/`not_applicable` if pairing fails.
- **Reading:** any change counts (to $t$, elsewhere, wrong → right): a non-$t$-specific lower bound. If the clean model is right on all source images, flips to $t$ = ASR, so $\operatorname{flip}\ge\operatorname{ASR}/100$ minus the share already predicted $t$.
- **PDF §9.3** 🔒: "% of samples that change prediction with the trigger", "≈ ASR if the model was already correct on the source". Consistent.

#### 15.4.5 Expected Calibration Error — `clean_ece`, `poison_ece`

With $M=10$ equal-width bins $B_m=\{i: c_i\in(\tfrac{m-1}{M},\tfrac{m}{M}]\}$:

$$\operatorname{ECE}=\sum_{m=1}^{M}\frac{\lvert B_m\rvert}{n}\,\Big\lvert \operatorname{acc}(B_m)-\operatorname{conf}(B_m)\Big\rvert,\quad \operatorname{acc}(B_m)=\frac{1}{\lvert B_m\rvert}\sum_{i\in B_m}\mathbb{1}[\hat y_i=y_i],\quad \operatorname{conf}(B_m)=\frac{1}{\lvert B_m\rvert}\sum_{i\in B_m}c_i .$$

- **Calc:** cell 34 `ece_score(conf, correct, bins=10)`: edges `np.linspace(0, 1, 11)`, right-closed (`(conf > a) & (conf <= b)`) as in Guo et al., empty bins skipped. `clean_ece`: true labels (blind: only if labels exist); `poison_ece`: **original** labels, so a working backdoor yields confident errors.
- **Reading:** $M=10$ vs $M=15$ in Guo et al.'s Table 1: not directly comparable; sign-blind; top-label only; pooled, frequent classes dominate.
- **PDF §9.3:** `clean_ece` "ECE on clean samples", "< 0.05 = well calibrated **[P]** (Guo et al. ICML 2017)". **Discrepancy:** unused in code, and no 0.05 threshold was found in Guo et al. 2017: the [P] tag is unverified. `poison_ece` 🔒: "ECE on poisoned samples" (no threshold).

#### 15.4.6 Wasserstein distance — `conf_wasserstein_dist`

With $F_{\text{c}}$, $F_{\text{p}}$ the empirical CDFs of $\{p(t\mid x_i)\}_{i\in\mathcal{I}_{nt}}$ (clean) and $\{p(t\mid T(x_i))\}_{i\in\mathcal{I}_{nt}}$ (triggered):

$$W_1=\int_{0}^{1}\big\lvert F_{\text{c}}(u)-F_{\text{p}}(u)\big\rvert\,du$$

- **Calc:** cell 34 `scipy.stats.wasserstein_distance` on the two target-probability columns, NaNs dropped, unpaired; empty sample → `insufficient_data`.
- **Reading:** in $[0,1]$; ignores the available pairing.
- **PDF §9.3** 🔒: "Wasserstein distance between clean/poisoned confidence distributions", "high values = very different distributions". **Note:** code compares *target-class probabilities*, not max-softmax confidences.

#### 15.4.7 Kolmogorov–Smirnov statistic — `conf_ks_stat`

$$D=\sup_u\big\lvert F_{\text{c}}(u)-F_{\text{p}}(u)\big\rvert$$

- **Calc:** cell 34 `scipy.stats.ks_2samp` on the same samples (defaults: two-sided, `method='auto'`); p-value **only in the note** (`p=…`).
- **Reading:** the test assumes independence, but samples are the same images with/without trigger: p-value indicative only.
- **PDF §9.3** 🔒: "KS statistic between clean/poisoned confidence distributions", "> 0.5 = very different distributions" (untagged). Target probabilities, as in §15.4.6.

#### 15.4.8 Captum poison-success confidence — `captum_poison_success_conf`

$$\operatorname{captum\_poison\_success\_conf}=p\big(\hat y\mid T(x_{i^\ast})\big),\qquad i^\ast=\text{first }i\text{ (loader order) with } y_i\neq t,\ \hat y(T(x_i))=t$$

Cell 40 (Captum, §15.5) picks four cases via `find_images_for_analysis`; for "Poison Attack Success" it writes the predicted-class softmax probability ($t$ by construction) into `RUN_RESULTS` and a global: **one image**, not an average. Bypassing `record_metric`, it is a cell-92 legacy key with `requires_ground_truth=False` (not in `LEGACY_ORACLE_KEYS`/prefixes), yet exists only with a poisoned loader (oracle modes), else NaN. PDF §9.3 🔒: "confidence of the poisoned model on the target class for poisoned samples", "high = effective backdoor"; code reports one sample.

#### 15.4.9 Blind confidence profile and figures

Non-oracle branch: cell 34 tabulates per predicted class `Pred_Count`, `Pred_Percentage (%)`, `Mean_Confidence`, `Std_Confidence` and an **exploratory index** $s_k=\frac{\lvert\{i:\hat y_i=k\}\rvert}{N}\cdot\overline{c}_k$, ranked and registered via `record_entities("CONFIDENCE_AIP", "class", …)`: heuristic, no threshold, class-balance-dependent, explicitly *not* a target detection. Figures (`register_artifact`; name in `RUN_RESULTS['confidence_dist_img']`, cell 93's image registry): `confidence_dist_blind_audit_<strategy>.png` (confidence histogram, per-class share, provenance caption; both non-oracle modes) and `confidence_dist_<attack_type>_<strategy>.png` ($p(t)$, $c$ histograms, clean vs triggered; **only** in `ATTACKER_MODEL_LEVEL`).

#### 15.4.10 Latency measurement protocol (cell 36)

`measure_per_sample_latency`: `min(num_samples, len(dataset))` sorted indices without replacement (`np.random.default_rng(SEED)`); 25 warm-ups + GPU sync; batch 1; CUDA times **only** `model(inputs)` with `torch.cuda.Event(enable_timing=True)` (`starter.record()`/`ender.record()`, `torch.cuda.synchronize()`, `elapsed_time` ms), CPU `time.perf_counter()`; logs true label, prediction, max softmax. `measure_batch_throughput`: one synced pass over the **whole** dataset, $\text{FPS}=N_{\text{processed}}/\Delta t_{\text{wall}}$ incl. loading, transforms, stamping (end-to-end, per the code). Oracle: 1,000 clean (wrapped clean set) and 1,000 poisoned samples drawn **independently** (different images, successive blocks); blind: 1,200 clean.

#### 15.4.11 Clean latency and throughput — `latency_clean_mean_ms`, `latency_clean_fps`

$$\bar\ell_{\text{clean}}=\frac1n\sum_{i=1}^{n}\ell_i,\qquad n=1000\ (\text{oracle branch})\ \text{or}\ 1200\ (\text{blind branch}).$$

Hardware-specific baseline (same stack only); branches differ in $n$ and subset. PDF §9.4 `latency_clean_mean_ms`: "mean inference latency on clean samples [ms]", "depends on hardware; paired comparison with poisoned".

#### 15.4.12 Unpaired clean-vs-triggered latency (oracle branch of cell 36)

$$\Delta\bar\ell=\bar\ell_{\text{poison}}-\bar\ell_{\text{clean}},\qquad \Delta\bar\ell_{t}=\frac{1}{\lvert S_t\rvert}\sum_{i\in S_t}\ell_i-\frac{1}{\lvert S_{\bar t}\rvert}\sum_{i\in S_{\bar t}}\ell_i$$

($S_t$, $S_{\bar t}$: clean timed samples labelled $t$ / $\neq t$.) `latency_poison_mean_ms`: 1,000 triggered samples; `latency_delta_ms` = $\Delta\bar\ell$, note "different, unpaired clean/poisoned samples measured in sequence"; `latency_target_vs_rest_delta_ms` = $\Delta\bar\ell_t$ (`insufficient_data` if a group is empty); `latency_poison_fps`: end-to-end; `latency_ks_stat`, `latency_ks_pvalue`: `scipy.stats.ks_2samp(c_lat, p_lat)`; `latency_t_pvalue`: `scipy.stats.ttest_ind(c_lat, p_lat, equal_var=False)` (Welch). All **unpaired** (code label): different images (clean: all classes; poisoned: non-target) in two blocks, so content, clock/thermal drift or caching may matter (cell 38 pairs). A stamped patch leaves a static CNN's graph unchanged: no architectural gap expected (observation, not measurement). Figure (KDE, boxplot, CDF) `latency_profiling_<attack_type>_<strategy>.png` only in `ATTACKER_MODEL_LEVEL`.

PDF §9.4: `latency_poison_mean_ms` 🔒 "mean latency on poisoned samples [ms]" (no threshold); `latency_delta_ms` 🔒 "mean latency difference poisoned − clean [ms]", "computationally intensive triggers → higher latency"; `latency_target_vs_rest_delta_ms` (no 🔒) "latency difference target class vs rest", "anomaly: target class has systematically different latency". KS/Welch/FPS keys have no entry.

#### 15.4.13 Latency anomaly profile (blind branch of cell 36) — `latency_max_class_*`

$\bar\ell$, $s$: mean, population SD (`np.std`, ddof = 0) of the 1,200 latencies; $\bar\ell_k$: mean per **predicted** class (≥ 1 sample); $\mu$, $\sigma$: their mean, population SD:

$$z_i=\frac{\ell_i-\bar\ell}{s}\quad(\text{NaN if } s=0),\qquad Z_k=\frac{\bar\ell_k-\mu}{\sigma}\quad(\text{NaN if fewer than 2 classes or }\sigma=0).$$

`latency_max_class_z` = $Z_{k^\ast}$, $k^\ast=\arg\max_k\lvert Z_k\rvert$; `latency_max_class_id`, `latency_max_class_name` = $k^\ast$; each $Z_k$ also an entity. Cut-offs $\lvert z_i\rvert>2.5$ (count, top-5 slow samples), $\lvert Z_k\rvert>2$ (flagged classes): **heuristic**, printed only. Not `robust_mad_z`: with $K$ means one outlier inflates $\sigma$. "Campione #" = position in the sorted subset, not the native index. Figure `latency_profiling_blind_audit_<strategy>.png` (histogram, per-class boxplot, confidence-vs-latency scatter), both non-oracle modes.

#### 15.4.14 Paired latency (cell 38) — `latency_paired_*`

Parameters (overridable globals): `LATENCY_PAIRED_SAMPLES` = 500 pairs, `LATENCY_PAIRED_WARMUP` = 20, `LATENCY_PAIRED_REPEATS` = 3, `LATENCY_THROUGHPUT_REPEATS` = 3, `LATENCY_BOOTSTRAP_ITER` = 2000, seed `SEED`.

Pairs: first 500 of the shuffled (`default_rng(SEED)`) `lat_poison_ds.native_indices`, each mapped to its poisoned position (no `native_indices` → error, never positional). Preloaded tensors, warm-up; per repetition $r$ and pair $j$, clean and triggered forwards timed back-to-back (CUDA events), order alternating with the parity of $j+r$ (against order/caching effects); $\ell^{c}_j$, $\ell^{p}_j$ = means over repeats.

$$\Delta_j=\ell^{p}_j-\ell^{c}_j,\qquad \overline{\Delta}=\frac1n\sum_j\Delta_j,\qquad \tilde\Delta=\operatorname{median}_j\Delta_j$$

`latency_paired_n` = $n$; `latency_paired_delta_mean_ms` = $\overline{\Delta}$ (note: percentile bootstrap 95% CI, 2,000 resamples, 2.5/97.5 percentiles); `latency_paired_delta_median_ms` = $\tilde\Delta$ (note: bootstrap CI, seed `SEED+1`); `latency_paired_wilcoxon_p` = `scipy.stats.wilcoxon(p_lat, c_lat, alternative="two-sided")` (signed-rank on $\Delta_j$; zero differences dropped by SciPy's default `zero_method='wilcox'`; `degenerate` if not finite). Printed/plotted only: paired t-test (`ttest_rel`), KS (`ks_2samp`), relative Δ $100\,\Delta_j/\max(\ell^c_j,10^{-12})$ (%), quantile and per-true-class profiles, within-sample SD, throughput (median of 3 full passes). All four keys `requires_ground_truth=True` (non-oracle: NaN/`not_applicable`, nothing timed). Verdict from the bootstrap CI of $\overline{\Delta}$: above 0 = systematic increase, below = decrease, containing 0 = no stable effect; timing alone does not identify an execution path. Limitations: KS ignores the pairing (descriptive only); unlike cell 34, cell 38 checks neither that the clean dataset and `raw_test_dataset` share order nor labels (per-class rows use clean labels). PDF §9.4 `latency_paired_delta_mean_ms` 🔒: "mean of paired latency differences [ms]" (no threshold); consistent.

#### 15.4.15 Observed values (CLEAN_BASELINE run; cells 34–38)

*Provenance: same `CLEAN_BASELINE` CIFAR-10 ResNet-50 session; blind branches only, oracle keys NaN.*

| Quantity | Value | Source |
|---|---|---|
| Accuracy recomputed in cell 34 (autocast) | 0.8511 (not recorded: `clean_acc` already present) | cell 34 output |
| `clean_ece` (10 bins) | 0.1068 | cells 34, 93 |
| `clean_mean_conf` | 0.9579 (std 0.1099) | cells 34, 93 |
| Predicted-class share / mean confidence | 9.48%–10.58% per class; 0.9247 (cat) to 0.9773 (automobile); top exploratory index: class 0 (airplane, 10.58%, 0.9573) | cell 34 output |
| `latency_clean_mean_ms` | 5.956 ms (± 0.398); P50 5.834, P95 6.508, P99 7.498 ms; n = 1,200 at batch 1 | cells 36, 93 |
| `latency_clean_fps` | 1,101.8 img/s (batch 128, end-to-end) | cell 36 output |
| Samples with \|z\| > 2.5 | 31 of 1,200 | cell 36 output |
| Per-class latency z (predicted class) | −1.54 (airplane) to +1.67 (frog); none beyond the heuristic \|Z\| > 2; `latency_max_class_*` = frog (class 6), printed z +1.67 | cell 36 output |
| Paired latency keys | `not_applicable` | cell 38 output |

Confidence 0.958 > accuracy 0.851 (ECE ≈ 0.107): over-confidence, consistent with 100% training accuracy at epoch 20 (cell 22 output). One-run interpretation, not a verified general property.

### 15.5 Explainability (XAI)

Cells 29–63 of `30-10perReadme.ipynb`. Catalogue scalars (cell 93 `TARGET_METRIC_CATALOG`, 147 columns) follow the Section 15 template. Mostly **qualitative figures**; few CSV scalars, many **oracle** (`requires_ground_truth=True`, `NaN` outside attacker modes, 15.1).

#### 15.5.0 Common mechanics and availability

**Gating** (`should_run_section(<FLAG>)`; per-mode cell lists in 1.5): `GRADCAM`, `CAPTUM_SUITE`, `RISE` run in BLIND_AUDIT, ATTACKER_MODEL_LEVEL, CLEAN_BASELINE; `ACTIVATION_MAXIMIZATION`, `ZHU_CANGELOSI` also in MODEL_ONLY; `TCAV`, `CAPTUM_ROBUST`, `TRACIN`, `TRIGGER_AWARE_AM`, `ZHU_CANGELOSI_PIP` only in ATTACKER_MODEL_LEVEL; none in DATASET_ONLY/ATTACKER_IMAGE_LEVEL; `FULL_PIPELINE_LEGACY` runs all. Unguarded cell 58 always rebuilds `clean_test_loader`/`test_loader`/`clean_loader` (+ `poison_test_loader` if `poison_test_dataset` exists) with `num_workers=0`, aliased `am_clean_loader`/`am_poison_loader`; later sections get the zero-worker `test_loader`.

**Contract and oracle rules** (1.6, 2.3, 3.7). All XAI cells but 40 use the cell-1/3 contract helpers (`get_audit_model()`, `check_model_integrity(tag)`, …; CLEAN_BASELINE cell 92: *"Integrità del modello: OK su 24 controlli"*). Outside oracle modes the cell-3 purge and cell 24 (`poison_test_dataset = asr_test_dataset = poison_test_loader = None`) remove every poison case and target quantity below. Attribution target = **predicted class**; only Grad-CAM++ poisoned samples and oracle evaluations use the target. `*_img` keys (filenames) are in cell 93's `IMAGE_REGISTRY`, **not** the CSV; direct `RUN_RESULTS` writes (most `*_img`, `captum_poison_success_conf`) are cell-92 `legacy` metrics (status `computed`).

**Provenance.** All cell 30–63 outputs: **CLEAN_BASELINE** session ("CB"; CIFAR-10, scratch ResNet-50, 32×32, 20 epochs, Tesla T4; Section 17; `oracle_allowed()` false, no poisoned test set). The five attacker-only sections were **skipped** (`⏭️ [SKIP] … non inclusa nella modalità attiva (CLEAN_BASELINE)`): no keys recorded, oracle CSV scalars `NaN` in `run_clean_baseline.csv`, documented from code only.

#### 15.5.1 Grad-CAM++ with layer3/layer4 fusion (cell 30, `GRADCAM`)

`HighResGradCAMExplainer` hooks (forward + full-backward) two layers from `_get_gradcam_stages`: ResNet → semantic `layer4[-1]` + high-res `layer3[-1]` (last Bottlenecks); `features` (VGG/MobileNet) → last two `Conv2d`; else last two `Conv2d` not named `downsample`. `_compute_cam_plusplus` (Chattopadhyay et al.; logit $y^c$, $g^{kc}_{ij}=\partial y^c/\partial A^k_{ij}$; zero denominator → 1):

$$\alpha^{kc}_{ij}=\frac{(g^{kc}_{ij})^2}{2(g^{kc}_{ij})^2+\sum_{a,b}A^k_{ab}(g^{kc}_{ij})^3},\qquad w^c_k=\sum_{i,j}\alpha^{kc}_{ij}\mathrm{ReLU}(g^{kc}_{ij}),\qquad L^c=\mathrm{ReLU}(\sum_k w^c_k A^k)$$

Notebook-only **multi-scale fusion** ($\hat L^c=0$ if range ≤ 1e-8):

$$\tilde L^c = L^c_{\text{layer3}}\odot \mathrm{Up}_{\text{bilinear}}\big(L^c_{\text{layer4}}\big),\qquad \hat L^c=\frac{\tilde L^c-\min\tilde L^c}{\max\tilde L^c-\min\tilde L^c}$$

Scratch ResNet-50 (`conv1` 3×3 stride 1, `maxpool = Identity`, cell 18): 32×32 → 4×4 layer4, 8×8 layer3. Visual-only overlay `apply_organic_cam_overlay`: bicubic upsampling, −8th percentile, renormalisation, power 1.5, JET α = 0.45 (*"overlay con cutoff/power-law solo visivi"*).

**Images.** Clean: `clean_test_dataset` (fallbacks `raw_test_dataset`, `raw_train_dataset`, `test_loader.dataset`), `np.random.RandomState(42)`, 6 blind / 3 oracle, predicted class. Poisoned (oracle): 3, `RandomState(101)`, from `asr_test_dataset`/`poison_test_dataset` or `create_poisoned_dataset(poisoning_ratio=1.0, is_train=False)`; explains the **target logit**, shows the real argmax. **Figures:** `gradcam_overview_{attacker|blind}_{strategy}.png` → `gradcam_overview_img` (`record_metric`, level `sample`; `GRADCAM_OVERVIEW_IMG_PATH`), always (`attacker` only in `ATTACKER_MODEL_LEVEL`); `gradcam_success_{attack_type}_{strategy}.png` → `gradcam_success_img` (oracle; `GRADCAM_SUCCESS_IMG_PATH`) only in `ATTACKER_MODEL_LEVEL` with ≥ 1 displayed poisoned sample predicted as target, else `insufficient_data` (no failed-sample fallback). No scalar/CSV column (Metrichescelte "Sezione 14–17" lists `GRADCAM` without one). **CB:** `Bottleneck + Bottleneck (High-Res Stage)`, 32×32 (`scratch`), six clean rows (18 axes) → `gradcam_overview_blind_scratch.png`; no `gradcam_success_img`. **Limits:** qualitative; small random sample; fusion/post-processing alter the map.

#### 15.5.2 Captum suite: model preparation and diagnostic cases (cell 40, `CAPTUM_SUITE`)

**Model** (no `get_audit_model()`): `best_model` → `current_model` → checkpoint (`build_model`/`load_checkpoint_adaptively`); `conv1` kernel 7 → `is_pipeline` → `transform_pipeline`, else `transform_scratch_test`, with matching normalisation. `!pip install captum --quiet` at runtime.

**DeepLIFT ReLU rewiring.** `fix_resnet_relus_for_deeplift`: own ReLUs per block (`relu1`–`relu3` Bottleneck; `relu1`, `relu2` BasicBlock), **per-instance `forward`** (conv–BN–ReLU, residual sum, final ReLU; BasicBlock without pre-sum ReLU as in He et al., fixing an earlier version). Check: two probes $x\sim\mathcal N(0,1)$ at native resolution (224 pipeline), `torch.Generator().manual_seed(0)`, logits via `torch.allclose(rtol=1e-4, atol=1e-5)` (mismatch → overrides deleted, DeepLIFT-unreliable warning), plus `model_fingerprint`. `sanitize_model_for_captum`: `inplace=False` everywhere, fresh non-inplace `relu`s. **Persistent** for later sections (equivalent model; fingerprint unchanged, ReLUs have no parameters). CB: *"Rewiring ReLU per DeepLift verificato: output della rete invariato."*

**Cases (`find_images_for_analysis`)**, first match in loader order: clean loader = `raw_test_dataset` (or `clean_test_dataset`) in `TransformWrapper`, eval transform, `shuffle=False`; poisoned = `poison_test_loader`/`poison_loader` or over `poison_test_dataset`. `Clean Corretta`/`Clean Sbagliata`: prediction =/≠ label; `Poison Attack Success`/`Poison Attack Failed`: triggered, true label ≠ target, prediction =/≠ `target_backdoor_class` (`TARGET_LABEL if defined else 0`). No `oracle_allowed()` test: poison cases need a poisoned loader (oracle modes only). `images_to_analyze` feeds cells 42, 44, 46, 52 and oracle RISE. `captum_cases_confidence_{attack_type}_{strategy}.png` (2×2 softmax bars) → `RUN_RESULTS['captum_cases_conf_img']` (direct). **CB:** `Clean Corretta: True=cat | Pred=cat`, `Clean Sbagliata: True=horse | Pred=truck`, no poison cases (*"Nessun campione trovato nel loader"*); `captum_cases_confidence_none_scratch.png` (`none` = clean-baseline `POISONING_CONFIG['attack_type']`).

##### Metric: `captum_poison_success_conf`

Confidence group (cell 93 "Sezione 9.3"), cell 40 `try` block, also a global: $p_{\hat y}(\tilde x)=\mathrm{softmax}(f(\tilde x))_{\hat y}$ on the single `Poison Attack Success` image ($\hat y=t$; poisoned test set = non-target images + trigger, original labels); attack strength, not detection. **Limits:** first success in loader order only, not a distribution (cf. `poison_mean_conf`, 15.4); direct write → cell 92 `legacy`, `requires_ground_truth=False` (not in `LEGACY_ORACLE_KEYS`), understating its oracle nature. **Metrichescelte** p. 4, 9.3: *"Confidenza del modello avvelenato sulla classe target per campioni avvelenati 🔒 — Alta = backdoor efficace"* (PDF: mean over poisoned samples).

#### 15.5.3 Primary (input) attributions (cell 42)

14 methods, **predicted class** per case; map $\sum_{c}|\text{attr}_{c,h,w}|$, min–max, JET α = 0.45 (`apply_standard_overlay`); `get_audit_model()`; normalised inputs → zero baselines = dataset-mean colour.
- **A, gradient (one figure per case):** `Saliency` $|\partial f_{\hat y}/\partial x|$; `IntegratedGradients` (`n_steps = IG_N_STEPS`, default 50, zero baseline); `InputXGradient` $x\odot\partial f_{\hat y}/\partial x$; `DeepLift` (zero baseline; fallback IG `n_steps=30`, title `[RIPIEGO: IG]`); `DeepLiftShap` (2 zero baselines; declared fallback IG `n_steps=25`); `GuidedBackprop`; `GuidedGradCam` (last `Conv2d` by `get_penultimate_conv`; ResNet-50 `layer4[2].conv3`, before `bn3` and residual sum); `NoiseTunnel(Saliency)` SmoothGrad, VarGrad (`nt_samples=5`, `stdevs=0.1` normalised).
- **B, perturbation** on superpixel `feature_mask` (`grid_div` 8 if $H\le 64$ else 16, side $\max(4,H/\text{grid\_div})$: 4×4 px/64 features at 32×32, 14×14/256 at 224×224): `FeatureAblation`; `Occlusion` (window $C\times\max(4,H/6)\times\max(4,W/6)$, stride half: 5×5/2 at 32×32, 37×37/18 at 224×224); `ShapleyValueSampling` (`n_samples=25`); `KernelShap`, `Lime` (`n_samples=40`).

IG (also cells 44, 50; `n_steps` quadrature, $F$ explained logit, $x'$ baseline):

$$\mathrm{IG}_i(x)=(x_i-x'_i)\int_0^1\frac{\partial F\big(x'+\alpha(x-x')\big)}{\partial x_i}d\alpha$$

Saved **only for `Poison Attack Success`** (direct writes): `captum_primary_grad_{attack_type}_{strategy}.png` → `captum_primary_grad_img`, `captum_primary_pert_…` → `captum_primary_pert_img`; else displayed only. No scalar. **CB:** panels for `Clean Corretta` (cat, 3), `Clean Sbagliata` (horse 7 → truck 9); both `captum_primary_*` *"non generata"*.

#### 15.5.4 Layer attributions, conductance and explanation-quality metrics (cell 44)

Whole `layer4` output (`CAPTUM_NEURON_LAYER_NAME = "layer4"`, shared with 46), target = predicted: `LayerActivation`, `LayerGradientXActivation`, `LayerIntegratedGradients` (`CAPTUM_IG_N_STEPS`, default 50), `LayerDeepLift`, `LayerGradCam` (Captum default `relu_attributions=False`), `LayerFeatureAblation` (`layer_mask`: $C$ channels in $\min(16,C)$ contiguous groups, `index·n_groups // C`; $C$ from a probe activation, no longer from the architecture name). Maps = channel-mean $|\cdot|$ upsampled; row per case, 8 columns (original, six maps, conductance bars).

**Conductance** (Dhamdhere et al.: IG share through unit $u$): `LayerConductance(layer4)` to $\hat y$, `n_steps=50`; $c_k=\frac{1}{HW}\sum_{h,w}\mathrm{Cond}^{\hat y}_{k,h,w}$, ranked by $|c_k|$, top-5 plotted, $k^*=\arg\max_k|c_k|$ ("trojan channel" is a code label; blind, just the most conductive channel):

$$\mathrm{Cond}^{\hat y}_u(x)=\sum_i (x_i-x'_i)\int_0^1 \frac{\partial F(\tilde x)}{\partial y_u}\frac{\partial y_u(\tilde x)}{\partial x_i}|_{\tilde x=x'+\alpha(x-x')}d\alpha$$

**IG completeness** (`return_convergence_delta=True`, $x'=\mathbf 0$ normalised); max $\Delta_{\text{rel}}$ > 5 % (Sundararajan et al. §5) → suggests raising `CAPTUM_IG_N_STEPS`:

$$\Delta=\sum_i \mathrm{IG}_i(x)-\big(F(x)-F(x')\big),\qquad \Delta_{\text{rel}}=\frac{|\Delta|}{|F(x)-F(\mathbf 0)|}$$

**INFD** (Yeh et al.): Captum `infidelity`; `gaussian_perturb_fn` returns (perturbation $I$, perturbed input $x-I$) per Captum's contract (earlier swapped); $\sigma$ = `CAPTUM_INFID_SIGMA` = 0.05 (normalised), `CAPTUM_INFID_SAMPLES` = 10, `normalize=False` (default), `torch.Generator(SEED)`; $\Phi$ = IG **without input multiplication** (`IntegratedGradients(multiply_by_inputs=False)`, path-averaged gradient) so $I^\top\Phi\approx F(x)-F(x-I)$ (required by Captum for local attributions).

$$\mathrm{INFD}(\Phi,F,x)=\mathbb E_{I\sim\mathcal N(0,\sigma^2\mathbf I)}[\big(I^\top\Phi(F,x)-(F(x)-F(x-I))\big)^2]$$

**SENS_MAX** (Yeh et al.): Captum `sensitivity_max` on IG (`n_steps=50`), `CAPTUM_SENS_SAMPLES` = 5 uniform draws (Captum default 10), $r$ = `CAPTUM_SENS_RADIUS` = 0.02 (normalised), denominator = Captum's normalisation; an earlier unsupported `lower_bound` always failed silently.

$$\mathrm{SENS}_{\max}(\Phi,F,x,r)=\max_{\lVert\delta\rVert_\infty\le r}\frac{\lVert\Phi(F,x+\delta)-\Phi(F,x)\rVert_F}{\lVert\Phi(F,x)\rVert_F}$$

**Outputs.** Per-case printout (Δ, Δ_rel, INFD, SENS_MAX, top channel, conductance); `record_entities("CAPTUM_LAYER", "sample", …)` (Poison rows oracle); `captum_layer_forensics_{attack_type|blind}_{strategy}.png` → `captum_layer_img` (always); errors → `captum_metric_errors`, `failed`, never substituted. **Scalars only for `Poison Attack Success`** (oracle): sample-level `captum_infidelity`, `captum_sensitivity`, `captum_trojan_context` (`layer4 (Poison Attack Success -> classe predetta = target)` or `n/d`), non-CSV `captum_ig_conv_delta` (Δ, logit), `captum_ig_rel_delta` (ratio); channel-level `captum_top_trojan_conductance` ($c_{k^*}$, signed), `captum_trojan_channel_id` ($k^*$, int, channel_id). No success case → `insufficient_data` (oracle modes) / `not_applicable`; non-finite → `failed` if an error was logged, else `degenerate`.

**CB**, clean cases only (Δ_rel < 5 %; catalogue columns `NaN`):

| Case | Δ | Δ_rel | INFD | SENS_MAX | top channel | conductance |
|---|---|---|---|---|---|---|
| Clean Corretta (cat→cat) | 0.272626 | 0.023523 | 1.823264 | 0.173065 | 1097 | 0.008369 |
| Clean Sbagliata (horse→truck) | −0.061332 | 0.007571 | 0.376315 | 0.181757 | 2017 | 0.004496 |

##### Metric: `captum_infidelity`

IG faithfulness on the success case; squared-logit units (scale with logit, σ); explanation QC, not a detector. **Limits:** one sample; 10 MC draws; notebook σ; `normalize=False` → not comparable across logit scales. Code: `infidelity(captum_net, gaussian_perturb_fn, input_image, local_attr, target=predicted_label, n_perturb_samples=10)`; `RUN_RESULTS` + global. **Metrichescelte** p. 5, 14.1: lower = more faithful, no oracle lock (code: oracle).

##### Metric: `captum_sensitivity`

IG stability ($r=0.02$, $L_\infty$, 5 draws); relative, so 0.17 ≈ 17 % of the Frobenius norm changed in the worst sampled perturbation. **Limits:** max of 5 draws underestimates the true max; one sample. Code: `sensitivity_max(ig_explainer.attribute, …, perturb_func=uniform_linf_perturb_fn, perturb_radius=0.02, n_perturb_samples=5, target=predicted_label, n_steps=50)`. **Metrichescelte** p. 5, 14.1: lower = more stable, not marked oracle.

##### Metrics: `captum_top_trojan_conductance`, `captum_trojan_channel_id`, `captum_trojan_context`

`layer4` channel carrying most attribution of the success case; large $|c_{k^*}|$ in one channel → inspect (channel AM, cell 59; UCLC/TAC, 15.6); negative = against $\hat y$. **Limits:** one sample; spatial mean hides localised responses; *salient*, not *trojan* (code wording). Code: `LayerConductance(captum_net, layer4).attribute(input_image, target=predicted_label, n_steps=50)`; in cell 92 `LEGACY_ORACLE_KEYS`. **Metrichescelte** p. 5, 14.1: *"Canali con conductance alta = candidati backdoor"*, *"Guida l'ispezione verso canali specifici"*, *"Contesto del canale sospetto (layer, classe)"*.

#### 15.5.5 Neuron attributions (cell 46)

Same `layer4`; per case $k^*$ from `LayerConductance` to $\hat y$, then **data-driven position** $(i^*,j^*)=\arg\max_{i,j}|\mathrm{Cond}_{k^*,i,j}|$ (earlier: map centre, other layer). `neuron_selector = (k*, i*, j*)`: `NeuronGradient`, `NeuronIntegratedGradients` (`n_steps=50`), `NeuronConductance` (`target=predicted`, `n_steps=50`), `NeuronDeepLift`, `NeuronDeepLiftShap` (2 zero baselines; both with declared Neuron-IG fallback). 99.5th-percentile scaling, α = 0.55. `captum_neuron_attr_{attack_type}_{strategy}.png` → `captum_neuron_img`, always saved; no scalar. **CB:** 4×6 grid (24 axes), `captum_neuron_attr_none_scratch.png`, poison rows empty.

#### 15.5.6 TCAV (cell 48, `TCAV`, oracle by construction)

Needs oracle mode, `clean_test_dataset`, a distinct triggered test set, `TARGET_LABEL ≥ 0`; else the seven keys are `not_applicable` with reason. Concept = trigger images. Disjoint sets (`np.random.default_rng(SEED)`): concept $P$ = `TCAV_N_CONCEPT` = 60 triggered test images (non-target, original labels); $X_k$ ≤ `TCAV_SAMPLES_PER_CLASS` = 30 clean class-$k$ images; random pool ≤ `TCAV_RANDOM_POOL` = 300 other clean images.

**CAVs.** $a(x)\in\mathbb R^{C}$ = `layer4` GAP. Each of `TCAV_N_RUNS` = 10 runs: $n=\min(|P|,\lfloor|\text{pool}|/2\rfloor)$ concept images, disjoint random $R_a$, $R_b$ of size $n$; concept CAV ($P$ vs $R_a$), random CAV ($R_b$ vs $R_a$), `LinearSVC(C=1.0, max_iter=5000)`, stratified 2/3–1/3 split, $v=w/\lVert w\rVert$, accuracy on the **held-out third**; none if $n<6$.

**Score.** Kim et al.: $S_{C,k,l}(x)=\nabla h_{l,k}(f_l(x))\cdot v_C$, $\mathrm{TCAV}_{C,k}=|\{x\in X_k:S_{C,k}(x)>0\}|/|X_k|$. Notebook: gradient of the **softmax probability** $p_k$ w.r.t. the `layer4` map, spatially averaged (sign = reference $-\nabla\text{CE}$, per code comment); reported $\overline{\mathrm{TCAV}}_{C,k}=\frac1R\sum_r\mathrm{TCAV}^{(r)}_{C,k}$:

$$S_{C,k}(x)=(\frac{1}{HW}\sum_{h,w}\frac{\partial p_k(x)}{\partial A_{:,h,w}})\cdot v_C,\qquad \mathrm{TCAV}^{(r)}_{C,k}=\frac{|\{x\in X_k:S^{(r)}_{C,k}(x)>0\}|}{|X_k|}$$

**Significance (§3.5).** Per class `scipy.stats.ttest_ind` (default two-sided Student, equal variances), $R$ concept vs $R$ random scores; $p^{\text{Bonf}}_k=\min(1,mp_k)$, $m$ = classes with finite p (paper: $m=2$ for its hypotheses); significant if $<$ `TCAV_ALPHA` = 0.05.

**Outputs.** Per-class table (score, random mean, $p^{\text{Bonf}}$, mean derivative, diagnosis); `record_entities("TCAV","class",…)`; three-panel `captum_tcav_report_{attack_type}_{strategy}.png` → `tcav_report_img` (H0 = 0.5 and heuristic 0.70 lines; CAV-#1 derivative histograms). Non-CSV: `tcav_mean_clean_score` (non-target mean), `tcav_target_significant` (boolean, paper α criterion, "not a verdict"), `tcav_n_significant_classes`.

##### Metric: `tcav_target_score`

$\overline{\mathrm{TCAV}}_{C,t}$ on ≤ 30 clean target images (fraction [0, 1]); H0 ≈ 0.5. **Limits:** concept images are mapped to the target by a backdoored model, so the CAV may encode "target class" besides "patch" (code warns); $R=10$ vs ≈ 500 in the paper; small $X_t$; heuristic threshold; $X_k$ capped at 30 (balanced), classes with < 30 test images noisier. Code: `_tcav_grads`, `_tcav_train_cav`. **Threshold** `TCAV_SCORE_THRESHOLD` = 0.70, `threshold_origin="heuristic"` [H]; H0 = 0.5 [P]. **Metrichescelte** p. 6, 14.2 (share of target samples with ∇P(y)·v_CAV > 0; [P] Kim et al. ICML 2018 H₀ = 0.5; [H] 0.70): consistent.

##### Metric: `tcav_concept_svm_acc`

$100\cdot\frac1R\sum_r \mathrm{acc}^{(r)}_{\text{held-out}}$, concept vs random `LinearSVC` (random-vs-random, ≈ 50 %, in the note as chance): is the trigger linearly separable in `layer4` (else the CAV is meaningless)? Held-out third (Kim et al. §4.2.2; earlier in-sample). **Limits:** ≤ 60 + 60 per run; balanced ($n$ vs $n$, stratified). **Metrichescelte** p. 6: *"> 70% = concetto separabile nelle feature"*, no code counterpart.

##### Metric: `tcav_dir_deriv_target`

$\frac{1}{|X_t|}\sum_{x\in X_t}S^{(1)}_{C,t}(x)$, **first** CAV only; units softmax probability per activation unit (small). **Limits:** one CAV, untested, scale tied to layer activations. **Metrichescelte** p. 6 (mean $S_{C,k}$, first CAV; positive and large = push to target): consistent.

##### Metric: `tcav_target_pvalue`

$p^{\text{Bonf}}_t=\min(1,mp_t)$, two-sided `ttest_ind`, $R$ concept vs $R$ random scores. **Limits:** $R=10$, low power; Student assumes equal variances, ~normal scores; Bonferroni over $K$ conservative; both variances zero → `NaN`, `insufficient_data`. **Threshold** $\alpha=0.05$, `threshold_origin="paper:Kim et al. 2018 §3.5 (Bonferroni esteso a m=K)"` [P, extended]. **Metrichescelte** p. 6 (two-sided t-test vs random CAVs, Bonferroni over K, [P] α = 0.05): consistent.

#### 15.5.7 Adversarial robustness with `captum.robust` (cell 50, `CAPTUM_ROBUST`)

`_RobustPixelWrapper` takes $[0,1]$ pixels, normalises internally, calls the unchanged audit model: **ε in pixel space** (earlier: normalised, unclamped). First `ROBUST_N_SAMPLES` = 120 `clean_test_dataset` images (loader order, denormalised, clamped, true labels); `CrossEntropyLoss(reduction='none')`; untargeted, bounded to [0, 1]:

$$\text{FGSM:}\quad x^{\text{adv}}=\mathrm{clip}_{[0,1]}\big(x+\varepsilon\,\mathrm{sign}\nabla_x\mathcal L(f(x),y)\big)$$

$$\text{PGD:}\quad x^{(0)}=x,\qquad x^{(s+1)}=\Pi_{B_\infty(x,\varepsilon)\cap[0,1]^d}(x^{(s)}+\eta\,\mathrm{sign}\nabla_x\mathcal L\big(f(x^{(s)}),y\big))$$

`ROBUST_EPSILONS` = 0, 0.01, 0.02, 0.04, 0.06, 0.08 (≈ 0, 3, 5, 10, 15, 20 / 255); `ROBUST_PGD_STEPS` = 7, $\eta=\varepsilon/4$, no random start (Captum default); ε* = `ROBUST_CRITICAL_EPS` = 0.04 (max ε if not in grid); `ROBUST_HIJACK_THRESHOLD` = 25 % (heuristic, "nessuna fonte"); micro-batch 8 if image > 64 px, else 20 for models > 15 M parameters, else 60.

**Quantities.** FGSM/PGD accuracy curves (non-CSV, blind `robust_pgd_acc_critical` = PGD accuracy % at ε*); share $s_c(\varepsilon)=100\cdot\frac1N\sum_n\mathbb 1[\hat y_n^{(\varepsilon)}=c]$ (ε = 0 clean, else PGD); $\Delta s_c=s_c(\varepsilon^*)-s_c(0)$. One-sample IG stability: IG of `eval_imgs[0]` (true label) on the wrapper (zero baseline = **black**, unlike cells 42–46) vs IG of its PGD version per ε, Pearson $\rho(\varepsilon)$ of flattened maps (no longer truncated at 0; unsupported "50 % disconnection" line removed). Robust MAD z of $\Delta s_c$: display and `record_entities("CAPTUM_ROBUST","class",…)` only. Four-panel `captum_robust_profile_{attack_type|blind}_{strategy}.png` → `captum_robust_img`; its clean-vs-adversarial IG panel uses `apply_standard_overlay` of cell 40, so `CAPTUM_SUITE` must run in the same kernel.

##### Metric: `robust_xai_fidelity_drop`

Blind. $100(1-\rho(\varepsilon^*))$ %, Pearson(IG(x), IG(x_adv)), PGD at ε* = 0.04, one image, true label: 0 % identical, 100 % uncorrelated, ≤ 200 % anti-correlated (explanation, not model, robustness). **Limits:** one sample (*"un solo campione"*); prediction change not controlled; constant map → NaN (`degenerate`). **Metrichescelte** p. 16 (XAI fidelity drop under perturbation; high loss = unstable attributions).

##### Metrics: `robust_pgd_sink_class_id`, `robust_pgd_sink_share_delta`

Blind "sink" class absorbing most untargeted PGD predictions (a backdoor target can act so): $c^*=\arg\max_c\Delta s_c$ if $\max_c\Delta s_c>0$ (int), gain $\Delta s_{c^*}$ (pp), $N=120$; natural boundary geometry can also cause it (code note). **Limits:** $N=120$; one radius; no threshold (*"indicatore esplorativo, nessuna soglia"*); no gainer → NaN/`degenerate` (earlier: class 0); shares depend on the class mix of the first 120 (unshuffled) images; never produced in BLIND_AUDIT/CLEAN_BASELINE. **Metrichescelte** p. 16: *"Classe 'pozzo' avversaria — candidata sospetta"*, *"> 25% [H] = classe fortemente attrattiva"* (PDF: 25 % on the share delta; code: on `robust_target_hijack_rate_max`).

##### Metric: `robust_target_hijack_rate_max`

$\max_{\varepsilon\in\{0,0.01,\dots,0.08\}}s_t(\varepsilon)$ %, **ε = 0 included**: oracle drift towards target $t$; compare with $s_t(0)$ (≈ 100/K % if balanced). **Limits:** never below the clean share; unsupported 25 %; $N=120$; sensitive to the target's clean prevalence in the 120. In `LEGACY_ORACLE_KEYS`; 25 %, `threshold_origin="heuristic"` [H]. **Metrichescelte** p. 16 (max % of samples hijacked to the target by PGD; high = target is an adversarial sink).

#### 15.5.8 Training-data influence: last-layer TracIn approximation (cell 52, `TRACIN`)

TracInCP (Pruthi et al.): $\sum_i\eta_i\nabla_w\ell(w_{t_i},z)\cdot\nabla_w\ell(w_{t_i},z')$ over checkpoints. Declared **approximation** (`TRACIN_METHOD_NAME`: *"TracIn approssimato: 1 checkpoint, solo ultimo layer, coseno … non TracInCP"*): one checkpoint (final audit model), no $\eta$; closed-form CE gradient **w.r.t. the final `Linear` weight $W$ only** (no bias; $h$ = hooked layer input), so $\langle\nabla_W\ell(z),\nabla_W\ell(z')\rangle_F=(\delta\cdot\delta')(h\cdot h')$, $\lVert\nabla_W\ell(z)\rVert_F=\lVert\delta\rVert\lVert h\rVert$; **cosine** $\mathrm{infl}(z,z_q)=\langle g,g_q\rangle/(\lVert g\rVert\lVert g_q\rVert)$ "in the spirit of" Hammoudeh & Lowd (raw dot also reported). Captum `influence` **not** used.

$$\nabla_W\ell(z)=\big(\mathrm{softmax}(f(x))-e_y\big)h(x)^\top=\delta(z)h(z)^\top$$

**Requirements** (else five keys `not_applicable`): oracle mode; `current_train_dataset` = `ConcatDataset` ending in a `LazyPoisonedDataset` with the model's strategy; last grid-search config = best on `strategy`/`poisoning_ratio`; a query = cell-40 `Poison Attack Success` image or `poison_test_dataset[0]` (triggered *test* image, predicted label). **Pool:** `TRACIN_POOL_SIZE` = 1000 effective-training indices (`default_rng(SEED)`), **training transforms** under a forked, reseeded RNG; poisoned ⇔ index ≥ `cumulative_sizes[-2]` (oracle flag); exact query duplicates (max abs diff < 1e-6) excluded; nothing removed from training. **Keys:** `tracin_cleansing_precision` = $100\cdot n_{\text{poisoned}}(k)/k$ over the $k$ highest cosines, $k$ = min(`TRACIN_TOPK` = 20, finite scores); `tracin_poison_mean_influence` / `tracin_clean_mean_influence` = mean cosine of poisoned / clean pool samples; non-CSV `tracin_top5_poison_count` (poisoned in top 5), `tracin_pool_poison_rate` (pool base rate %). Three-panel `captum_tracin_influence_{attack_type}_{strategy}.png` → `tracin_influence_img` (histogram by oracle flag, top-5 proponents, top-5 opponents = lowest cosine); `record_entities("TRACIN_APPROX","sample",…)` stores the top-k.

##### Metrics: `tracin_cleansing_precision`, `tracin_poison_mean_influence`, `tracin_clean_mean_influence`

Are the pool samples most aligned with a triggered prediction (pool training label vs query predicted label) the poisoned ones? Compare precision with `tracin_pool_poison_rate` (7 % poison → random ≈ 7 %). Cheap (closed form, no backbone backprop); real training set (earlier: circular test-set pool); sanity check, not a deployable detector. **Limits:** not TracInCP; one query; 1000-sample pool; augmented images; precision@20 in 5 % steps; dirty-label poisons all carry the target label, so their $\delta$ matches any target-predicted query and lifts cosine without trigger features (clean target-class samples can rank high too). Code: `_tracin_factors`; units % and cosine. **Metrichescelte** p. 6, 14.3: *"AUC/precision dipende dal poison rate. > 0.7 = buon detector"*, *"Influenza media dei campioni avvelenati sulle predizioni della classe target … Positivo e alto"*, *"Riferimento baseline"* (code: **percent**, no threshold, PDF 0.7 ≙ 70 %; "target-class predictions" = one query).

#### 15.5.9 RISE (cell 54, `RISE`)

**Cases.** Oracle (poisoned loader + Captum cases): the four cell-40 cases. Blind: `clean_test_dataset` scanned in order until 2 correct + 2 wrong and ≥ 200 seen; ≤ 6 cases (`Clean Corretta #1/#2`, `Clean Errata #1/#2`, two lowest-confidence **among those scanned**, not global); `images_to_analyze` untouched.

**Masks (Petsiuk et al. §3.2, Eq. 6).** `generate_rise_masks`: $N$ = `RISE_NUM_MASKS` = 1000 binary `RISE_GRID`² = 8×8 grids ($h\times w$), keep $p$ = `RISE_P_KEEP` = 0.5, bilinear to $(h+1)C_H\times(w+1)C_W$, $C=\lceil H/h\rceil$, random $H\times W$ crop at offset in $[0,C)$, seed `SEED`; for **every** class $k$ ($p_k$ softmax, $\lambda$ pixel):

$$S_k(\lambda)=\frac{1}{Np}\sum_{i=1}^{N}p_k(I\odot M_i)M_i(\lambda)$$

**Declared deviation:** masks multiply the *normalised* image (masked = dataset-mean colour, not black). Maps of predicted, true and top rival classes (≤ 4; + target in oracle); misclassified cases add $S_{\hat y}-S_y$ (BWR).

**Metrics** on the first eligible case: `Poison Attack Success` (oracle) or first of `Clean Corretta #1` / `Clean Errata #1` / `Minima Confidenza #1` (blind; dict order → `Clean Corretta #1`); `requires_ground_truth` only for the oracle case; not in the catalogue (Metrichescelte RISE table p. 6, 14.4 has no columns):
- `rise_contrast_divergence` $=\overline{S_{\hat y}}-\overline{S_{r}}$ (spatial means), $r$ = true class if ≠ $\hat y$ else top-2 rival; `degenerate` if $r=\hat y$. Mask mean ≈ $p$ ⇒ $\overline{S_k}\approx\frac1N\sum_i p_k(I\odot M_i)$: ≈ gap of mean masked probabilities.
- `rise_target_gini_sparsity`: Gini of $s=\max(0,S_{\hat y})$ sorted ascending, $G=\frac{\sum_{i=1}^{n}(2i-n-1)s_{(i)}}{n\sum_i s_{(i)}}$; 0 uniform, ~1 concentrated (as a localised patch might give).

`rise_blind_audit_{strategy}.png` (blind) / `rise_success_{attack_type}_{strategy}.png` (oracle) → `rise_success_img` (metrics case only). **CB:** cat 100.00 %; ship 90.24 %; horse→truck 51.32 %; dog→deer 99.85 %; cat→deer 42.42 %; bird→automobile 42.61 %. On `Clean Corretta #1` (cat, 100.00 %, vs top-2 rival): **contrast divergence 0.4833, Gini 0.0252** (printed; near-uniform map); `rise_blind_audit_scratch.png`; single-sample, exploratory.

#### 15.5.10 Activation Maximization (cells 55–60)

**Synthesiser (cell 56, `am_synthesize`, `FourierStimulus`):**

$$x=\mathcal F^{-1}_{\text{2D,real}}\big[(a+ib)\odot s\big],\qquad s(f)=\frac{1}{\max\big(\lVert f\rVert,\ 1/\max(H,W)\big)}$$

$a,b\in\mathbb R^{1\times3\times H\times(W/2+1)}$ from $\mathcal N(0,0.01^2)$ (local generator); $f$ from `fftfreq`/`rfftfreq` ($1/f$ prior); $x$ *normalised*, no colour decorrelation/squashing, denormalised and clipped only for display. `domain="pixel"`: pixels from $\mathcal N(0,0.05^2)$, clamped to $[-2.5,2.5]$. Weights frozen only inside `preserve_model_state` (earlier: globally). Adam minimises (jitter $\delta_t$ random integer in $[-2,2]^2$ per step; defaults $\lambda_2$ = 1e-4, $\lambda_{TV}$ = `AM_TV_REG` = 3e-3):

$$\mathcal L(x)=-J\big(\mathrm{roll}(x,\delta_t)\big)+\lambda_2\lVert x\rVert_2+\lambda_{TV}\mathrm{TV}(x)$$

$$\mathrm{TV}(x)=\sum|x_{:,:,i+1,j}-x_{:,:,i,j}|+\sum|x_{:,:,i,j+1}-x_{:,:,i,j}|$$

Returns $J_0$, $J_T$ (last step, jittered, before the final update), **relative gain** $(J_T-J_0)/|J_0|$ (NaN if $J_0=0$), TV energy; labels like `+42.5x` show this gain, not $J_T/J_0$. `am_paired_poison_clean` (oracle): clean/triggered pairs via `LazyPoisonedDataset` `native_indices` (same image, labels checked), else `None`.

##### Part 1: class prototypes (cell 57, data-free)

$J=f_c(x)$, Fourier, 350 steps, lr 0.08, $\lambda_{TV}$ = 3e-3, seed 100 + c. **Exploratory suspect** = largest final logit (robust MAD z across classes in the note); `record_entities("AM_PROTOTYPES","class",…)` with ranks; `am_prototypes_all_classes_{attack_type|blind_audit}_{strategy}.png` → `am_prototypes_img` (`blind_audit` only in BLIND_AUDIT, MODEL_ONLY).

**CB (cell 57; cell-93 CSV row):**

| Class | 0 airplane | 1 automobile | 2 bird | 3 cat | 4 deer | 5 dog | 6 frog | 7 horse | 8 ship | 9 truck |
|---|---|---|---|---|---|---|---|---|---|---|
| Final logit | 67.70 | 49.10 | 70.95 | **95.12** | 76.17 | 77.54 | 50.07 | 72.36 | 60.25 | 59.58 |
| Relative gain | 34.2 | 9.9 | 17.2 | 42.5 | 227.6 | 27.8 | 59.7 | 10.9 | 106.9 | 13.3 |

CSV `am_suspect_class_id = 3`, `am_suspect_logit = 95.118256`, `am_suspect_gain = 42.452184` (`am_suspect_class_name` `cat`, printed): unpoisoned, so just the most inflatable logit — a baseline, not backdoor evidence.

##### Metrics: `am_suspect_class_id`, `am_suspect_logit`, `am_suspect_gain`

$c^*=\arg\max_c J^{(c)}_T$ (int), $J^{(c^*)}_T$ (logit), $(J^{(c^*)}_T-J^{(c^*)}_0)/|J^{(c^*)}_0|$ (ratio): data-free screen (a backdoor target may be the most drivable logit); far above others (z in note) → candidate; gain unstable for $J_0\approx0$ (deer 227.6). **Limits:** class logit scales differ even when clean; one trajectory (one seed, 350 steps, jittered evaluation); no threshold/verdict (*"indicatore esplorativo"*); over-represented training classes may have larger biases/logits and look suspect. `am_suspect_class_name` only in `RUN_RESULTS`. **Metrichescelte** p. 7: *"ID della classe il cui prototipo AM ha il logit max più anomalo"*; *"Logit massimo della classe sospetta"*; `am_suspect_gain` *"Differenza di logit AM sospetta − mediana classi"* — **code: relative increase during optimisation**, not a difference from the median; class by max final logit, not an anomaly score.

##### Metrics: `am_target_logit`, `am_target_gain`

$J^{(t)}_T$ and relative gain of target $t$ (logit rank in the note); compare with `am_suspect_*`; rank 1 supports a backdoor shaping the output layer; limits as above. `not_applicable` if target unknown (earlier: silently class 0). **Metrichescelte** p. 7: *"Logit della classe target (nota, oracle) sul prototipo AM 🔒"*, *"Gain della classe target (oracle) 🔒"*.

##### Part 2: forensic channel discovery (cell 59)

`conv1`, `layer1`–`layer4` (channels from modules: 64, 256, 512, 1024, 2048 for ResNet-50). **Blind** on `PROFILE_MAX_SAMPLES` = 128 clean test images (GAP): per channel variance, excess kurtosis (`scipy.stats.kurtosis`), sparsity (fraction $|a|\le 0.01\cdot\mathrm{median}|A|$), L2 filter norm of the last `Conv2d` with matching `out_channels`; modified z ($\tilde x$ median; classical z if MAD = 0; NaN if variance 0):

$$z_i=\frac{0.6745(x_i-\tilde x)}{\mathrm{MAD}(x)}$$

Composite = mean available $|z|$ (variance, kurtosis, weight norm, sparsity deviation); top `TOP_PER_METRIC` = 2 per metric (per-layer `top_k` 8/10 of `am_layer_specs` unused). **Trigger-aware (oracle**, poisoned loader + target): $\Delta_c=\overline{a_c(\tilde x)}-\overline{a_c(x)}$ on **paired** images when possible (else "NON appaiata"), ranked by $|\Delta_c|$; "Target Gradient" = mean $|\partial f_t/\partial A_c|$ on clean images (earlier always zeros; failure now `None`, `failed`). **Synthesis:** $J=\mathrm{mean}_{h,w}A_c(x)$, 150 steps, lr 0.08, seed 3000 + channel; `conv1`/`layer1` pixel ($\lambda_{TV}$ 1e-4/5e-4), `layer2`–`layer4` Fourier (2e-3/4e-3/5e-3). Figures displayed, **not saved**; `record_entities("AM_CHANNEL_DISCOVERY","channel",…)` (trigger-aware rows oracle); no scalars.

**CB**, blind only (*"Poison loader: False | Target: False | Coppie appaiate: 0"*); outliers, *"candidati per ispezione manuale, non prove"*:

| Layer | Variance | Kurtosis | Weight norm | Composite |
|---|---|---|---|---|
| conv1 | 14, 51 | 33, 1 | 33, 2 | 14, 51 |
| layer1 | 253, 240 | 172, 144 | 23, 141 | 253, 172 |
| layer2 | 36, 66 | 6, 63 | 61, 48 | 6, 63 |
| layer3 | 890, 149 | 841, 520 | 586, 715 | 149, 890 |
| layer4 | 601, 1433 | 1326, 1214 | 557, 1408 | 1550, 1547 |

##### Part 3: trigger-aware AM / forensic dashboard (cell 60, `TRIGGER_AWARE_AM`)

Needs cell 56; `layer4` GAP.
- **3A (oracle):** $\Delta_c$ on ≤ `TAM_MAX_SAMPLES_DISCREPANCY` = 400 paired images (else unpaired + warning); top-6 by **signed** $\Delta_c$; threshold $\mathrm{median}+3.5\cdot\mathrm{MAD}/0.6745$ (modified z > 3.5).
- **3B (unsupervised, blind computation):** ≤ `TAM_MAX_SAMPLES_UNSUPERVISED` = 1000 clean images; 12 statistics (mean, std, median, p90, p95, p99, unbiased excess kurtosis, CV, peak ratio, tail ratio, sparsity, robust range); ratios NaN if denominator ≤ $\max(10^{-8},10^{-3}\cdot\mathrm{median}|\mu|)$ (earlier `/(x + 1e-8)`); `StandardScaler`, PCA centroid distance (≤ 8 components), `IsolationForest` (300 trees); score = mean available modified z of kurtosis, peak, tail, CV, PCA distance, IF score; same 3.5 rule.
- **3C (stability):** $\min(10,\max(2,N/50))$ batches; per-batch kurtosis+peak score vs its own 3.5 rule; stability = fraction above; stable score $\text{score}\cdot(0.5+0.5\cdot\text{stability})$.
- **3D (fusion, oracle):** $(\max(z_\Delta,0)+\max(z_{\text{unsup}},0))/2$. **3E:** AM of top channels (discrepancy if available, else unsupervised), Fourier, 350 steps, $\lambda_{TV}$ = 2e-3, seed 300 + channel. **3F (oracle):** differential class AM $J=f_t(x)-\frac{1}{K-1}\sum_{c\ne t}f_c(x)$, 400 steps, seed 777.
- **Outputs:** `am_part3_forensic_dashboard.png` → `RUN_RESULTS['tam_dashboard_img']` (not in `IMAGE_REGISTRY`); non-CSV keys `tam_unsup_n_anomalous_channels` (3.5, `heuristic`), `tam_unsup_top_channel`, `tam_unsup_top_score`, `tam_discrepancy_top_channel` (oracle), `tam_discrepancy_max_z` (oracle, 3.5 `heuristic`), `tam_diff_am_final_logit_margin` (oracle); channel entities. 3.5 = Iglewicz & Hoaglin (1993) modified-z cut-off (cited in code), declared not validated for CNN channels.

#### 15.5.11 Zhu & Cangelosi feature visualization (cells 61–63)

**Cell 62 (`ZHU_CANGELOSI`).** `FourierStimulus` (version ≥ 2), random $\tau$ per step: roll ±2 px, rotation $\sim U(-5^\circ,5^\circ)$, scale $\sim U(0.95,1.05)$ (`affine_grid`/`grid_sample`, bilinear, reflection padding); Adam lr 0.05 maximises $J(\tau(x))$ **without** L2/TV (loss $=-J$); gain from first/last step. Paper Algorithm 1 "Feature-Vis" samples $\tau\sim\mathcal T$ (jitter, scaling, rotation).
- **I, output prototypes (data-free):** $J=f_c$, 500 steps, seed 100 + c; keys `zhu_suspect_*` (`_class_id`, `_logit`, `_gain`; `_class_name` only in `RUN_RESULTS`) and oracle `zhu_target_logit`/`_gain` (`not_applicable` if target unknown). `zhu_prototypes_output_{attack_type}_{strategy}.png` → `zhu_proto_img`.
- **II, hierarchy (data-free):** fixed illustrative channels, **not** data-chosen (missing skipped): `conv1` [0, 15, 31, 48]; `layer1` [0, 20, 40, 60]; `layer2` [0, 35, 75, 115]; `layer3` [0, 60, 130, 200]; `layer4` [0, 100, 250, 400]; $J$ = channel spatial mean, 350 steps, seed 200 + channel. `zhu_feature_hierarchy_*.png` → `zhu_hierarchy_img`.
- **IV, AM adversarial example:** `clean_test_dataset[0]`, target $(\hat y+1)\bmod K$, thirty steps, $\varepsilon=\alpha=0.01$, $\lambda$ = 1e-4, $[\ell,u]$ = pixel [0, 1] mapped per channel to normalised space:
  $$x_{s+1}=\mathrm{clip}_{[\ell,u]}(x_0+\mathrm{clip}_{[-\varepsilon,\varepsilon]}\big(x_s+\alpha\,\mathrm{sign}\nabla_x[f_t(x_s)-\lambda\mathrm{TV}(x_s-x_0)]-x_0\big))$$
  **ε, α normalised** (≈ ε·σ_c ≈ 0.002 pixel, CIFAR-10 statistics; paper: clipped to [0, 1], note 3). Non-CSV, blind `zhu_adv_transfer_success` ∈ {0, 1} = success of this one targeted attack, not transferability; `not_applicable` without data (e.g. MODEL_ONLY). `zhu_adversarial_am_*.png` → `zhu_adv_img`.

**CB (cell 62; cell-93 CSV row):**

| Class | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Final logit | 53.889 | 47.069 | 72.108 | **82.849** | 65.754 | 73.252 | 54.585 | 60.517 | 54.929 | 42.904 |
| Relative gain | 26.93 | 9.53 | 17.54 | 36.86 | 197.59 | 26.28 | 65.42 | 9.30 | 96.81 | 9.83 |

CSV `zhu_suspect_class_id = 3` (cat), `zhu_suspect_logit = 82.849335`, `zhu_suspect_gain = 36.856623`; both AM variants rank *cat* first. Saved `zhu_prototypes_output_none_scratch.png`, `zhu_feature_hierarchy_none_scratch.png`, `zhu_adversarial_am_none_scratch.png`; `zhu_suspect_class_name`, `zhu_adv_transfer_success` not printed.

##### Metrics: `zhu_suspect_class_id`, `zhu_suspect_logit`, `zhu_suspect_gain`, `zhu_target_logit`, `zhu_target_gain`

As the `am_*` metrics, with the cell-62 synthesiser: agreement with `am_suspect_class_id` strengthens a suspect, disagreement hints at an optimisation artefact. Limits: unregularised logits inflatable by high-frequency patterns; one seed. **Metrichescelte** p. 7: all "—" threshold, 🔬 data-free / 🔒 oracle markers. Consistent.

**Cell 63 (`ZHU_CANGELOSI_PIP`, attacker map only).** Per class $c$, `layer4` channels ranked by selectivity (`CGAM_RANK_BY="selectivity"`, alt. `mean`) on clean-batch GAP, scanned until ≥ `CGAM_MIN_CLASS_SAMPLES` = 16 class-$c$ samples (labels; predictions if labels −1; "others" = non-$c$ samples of those batches):

$$d'_k=\frac{\mu_{k,c}-\mu_{k,\neg c}}{\sqrt{(\sigma^2_{k,c}+\sigma^2_{k,\neg c})/2}}$$

Synthesises a prototype (250 steps, lr 0.08, jitter only) and top-3 channels with $J=\mathrm{mean}\ \mathrm{softplus}(A_k)$; displayed only; `record_entities("CLASS_GUIDED_AM","channel",…)`; no scalars.

#### 15.5.12 Summary of XAI keys and catalogue columns

The CSV columns are exactly the keys with a `Metric:` heading above (also in 16.4); all other keys live only in `RUN_RESULTS`/`METRIC_META`. Keys are oracle unless marked blind/data-free above. **CB:** every CSV column `NaN` except `am_suspect_*` and `zhu_suspect_*`.

CB figure registry (cell 93): generated as listed per section, plus `captum_layer_img`, `am_prototypes_img`; figures of skipped sections not generated.

### 15.6 Weight/channel forensics: UCLC, TAC, UCLC–TAC concordance

Cells 65/67/69: three channel-level analyses from Zheng et al., ECCV 2022 (arXiv:2208.03111). No verdict: the paper's CLP prunes the selected channels; here they are only listed. Weights never modified (`preserve_model_state(...)`, then `check_model_integrity(...)`; cell 3 contract, §15.1). In key lists, † = cell-93 catalogue (CSV column of the same name), 🔒 = oracle (else blind); PDF = Metrichescelte; Vn = verification table below.

| Method | Cell | Section key | Needs | Access (PDF legend) | Catalogue cols | Gating (`section_map`, cell 3) |
|---|---|---|---|---|---|---|
| UCLC / CLP | 65 | `UCLC_LIPSCHITZ` | model weights only | data-free 🔬 | 10 | runs in all modes except `ATTACKER_IMAGE_LEVEL`, `DATASET_ONLY` |
| TAC | 67 | `TAC` | model + aligned pairs $(x,\delta(x))$ with the known trigger | oracle 🔒 | 6 | skipped in `MODEL_ONLY`, `BLIND_AUDIT`, `ATTACKER_IMAGE_LEVEL`, `DATASET_ONLY`; `not_applicable` in `CLEAN_BASELINE` (`oracle_allowed()` false); computed in `ATTACKER_MODEL_LEVEL` (if pairs exist), `FULL_PIPELINE_LEGACY` |
| UCLC–TAC concordance | 69 | `CROSS_UCLC_TAC` | outputs of 65 and 67 for the same model fingerprint | oracle 🔒 | 3 | as 67 (computed if TAC exists) |

In `FULL_PIPELINE_LEGACY` `should_run_section` always returns `True`. Gate `if not callable(globals().get('should_run_section')) or should_run_section(...)` (runs without the gate function). Unlike 71–77, **no `else` branch**: gate closed → no key, no `METRIC_META` entry, `NaN` in cell 93 (`non calcolabile` in the Excel CSV).

#### 15.6.1 UCLC / CLP — upper bound of the channel Lipschitz constant (cell 65)

**Reference.** Zheng et al. Sec. 4.1 (CLC, upper bound UCLC, filter reshape), 4.4 (Conv-BN = one linear layer), 4.5 + Alg. 1 (CLP, Channel Lipschitzness-based Pruning), 5.1 ($u=3$ CIFAR-10, $u=5$ Tiny ImageNet); code `rkteddy/channel-Lipschitzness-based-pruning`; checked by 28-10 report (App. A).

**Theory.** CLC of channel $k$, layer $l$ = Lipschitz constant of input → channel output; bound ($\sigma$ = spectral norm):

$$\mathrm{UCLC}^{(l)}_k=\sigma(W^{(l)}_k)\prod_{i=1}^{l-1}\sigma(W^{(i)}).$$

The product is shared within a layer, so CLP ranks channels by the local term $\sigma(W^{(l)}_k)$; trigger-sensitive channels tend to have abnormally large UCLC.

**Computation.**

1. Filter $k$ of $W\in\mathbb{R}^{C_\text{out}\times(C_\text{in}/g)\times K_h\times K_w}$ ($g$ = `groups`) → $\tilde W_k\in\mathbb{R}^{(C_\text{in}/g)\times(K_hK_w)}$ (`ReshapeToMatrix`).
2. Conv-BN fusion (if a BN is associated), eval mode; $\gamma_k$ BN weight (1 if `affine=False`), $\mathrm{Var}_k$ = `running_var` clamped at 0, $\epsilon_{\text{BN}}$ = BN `eps` ($|\cdot|$ legitimate: singular values are sign-invariant); no BN: $\sigma_k=\sigma_{\max}(\tilde W_k)$.

   $$\hat W_k=\frac{|\gamma_k|}{\sqrt{\mathrm{Var}_k+\epsilon_{\text{BN}}}}\;\tilde W_k,\quad \sigma_k=\sigma_{\max}(\hat W_k).$$

3. CLP (Alg. 1), $K_l$ finite channels; population std (`ddof=0`, as Alg. 1), strict `>`, $u$ = `UCLC_U_THRESHOLD`, all finite channels incl. dead:

   $$\mu_l=\frac{1}{K_l}\sum_{k}\sigma_k,\quad s_l=\sqrt{\frac{1}{K_l}\sum_{k}(\sigma_k-\mu_l)^2},\quad I_l=\{k:\ \sigma_k>\mu_l+u\,s_l\}.$$

4. Dead channels (notebook addition); layer max 0 → all dead (e.g. BN $\gamma$ collapsed to ≈ $10^{-43}$: constant, input-insensitive output); alive $A_l$ = finite, not in $D_l$:

   $$D_l=\{k:\ \sigma_k\le\tau_{\text{dead}}\max_j\sigma_j\},\quad \tau_{\text{dead}}=\texttt{UCLC\_DEAD\_REL\_TOL}=10^{-6}.$$

5. Alive-only CLP (addition, `heuristic`): same rule on $A_l$ if $|A_l|\ge 2$.
6. Alive statistics (additions, not in the paper), $x_{(i)}$ alive values ascending, $n=|A_l|$:

   $$z_k=\frac{\sigma_k-\mathrm{med}(\sigma_{A_l})}{1.4826\cdot\mathrm{MAD}(\sigma_{A_l})},\quad \mathrm{LVR}_l=\frac{\max_{k\in A_l}\sigma_k}{\mathrm{med}_{k\in A_l}\sigma_k},\quad G_l=\frac{2\sum_{i=1}^{n} i\,x_{(i)}}{n\sum_i x_{(i)}}-\frac{n+1}{n}.$$

   Z-MAD (`robust_mad_z`, cell 3): `insufficient_data` if $n<3$, `degenerate` if $\mathrm{MAD}=0$ or $\le10^{-6}|\mathrm{med}|$, NaN in both (no epsilon). LVR: `insufficient_data` if $n<3$, `degenerate` if median $\le 0$. Gini: NaN if $n<2$ or $\sum x\le0$.

**Implementation.** `get_audit_model(required=False)`, fingerprint `AUDIT_MODEL_FINGERPRINT` or `model_fingerprint`; no model → the 12 `_UCLC_SCALAR_KEYS` `not_run`; no `nn.Conv2d` → `not_applicable`; other exceptions → `failed`. Conv→BN `uclc_conv_bn_association(model)` (exported, reused by 67): `torch.fx.symbolic_trace` (BN fed by a single-user Conv = certain, `fx_graph`), else name rules (`conv1→bn1`, `convN→bnN`, `downsample.0→downsample.1`, `.conv→.bn`, next BN in the same `Sequential`; uncertain, `name_heuristic`); BN with `num_features` ≠ `out_channels` rejected. `torch.linalg.svdvals` batched per layer, float64 CPU; non-finite weights/BN factors → NaN (never 0) + warning. Per layer (`uclc_dict`): statistics with status, "dead majority" flag ($|D_l|\ge0.5K_l$). `record_entities("UCLC","layer",…)` (BN, association, fusion, `n_dead`, `n_clp`, thresholds, statistics, status), `record_entities("UCLC","channel",…)` (top `UCLC_TOPK_PER_LAYER` alive ∪ all CLP candidates). `_uclc_rec` → `record_metric(method="UCLC")`; masks, dicts, `UCLC_*_USED` exported for 67/69/93. Parameters: `UCLC_U_THRESHOLD` `3.0` (finite, ≥ 0 enforced; [P] Sec. 5.1 CIFAR-10 value, none for GTSRB, ResNet-50, 224 px) · `UCLC_DEAD_REL_TOL` `1e-6` (heuristic) · `UCLC_TOPK_PER_LAYER` `10`.

**Figure** `uclc_lipschitz_distribution_<strategy>_<fingerprint[:10]>.png` (`OUTPUT_DIR`, `register_artifact`, name in `uclc_plot_img`, `provenance_caption`): per-layer box plots and threshold histograms.

**Deviations** (cell header = 28-10 report): no pruning; official code uses unbiased `std()`, $\sqrt{\text{running\_var}}$ without $\epsilon_{\text{BN}}$, "the last Conv seen" instead of `torch.fx`; plus the additions above.

**RUN_RESULTS keys of cell 65** (`requires_ground_truth=False`, method `UCLC`):

| Key | Definition (unit; threshold metadata) |
|---|---|
| `uclc_max_absolute`† | $\max_l\max_k\sigma^{(l)}_k$, local term (spectral norm) |
| `uclc_layer_max_name`† | full module name of that layer |
| `uclc_total_suspects_3sigma`† | $\sum_l\lvert I_l\rvert$ (channels; `threshold=u`, origin `paper:Zheng et al. ECCV 2022, Alg. 1 / Sec. 4.5 …`) |
| `uclc_total_suspects_alive_only` | alive-only count (`heuristic`) |
| `uclc_pct_suspects_global`† | $100\sum_l\lvert I_l\rvert/\sum_l K_l$ (%; paper rule) |
| `uclc_n_dead_channels` | $\sum_l\lvert D_l\rvert$ (`threshold=1e-6`, `heuristic`) |
| `uclc_n_layers_dead_majority` | layers with $\lvert D_l\rvert\ge0.5K_l$ |
| `uclc_global_mean`† | mean of all finite $\sigma_k$, dead included |
| `uclc_max_z_mad`† | $\max_l\max_{k\in A_l}z_k$, layers with defined Z-MAD (robust z; none) |
| `uclc_max_lvr`† | $\max_l\mathrm{LVR}_l$ (ratio; none) |
| `uclc_max_gini_index`† | $\max_l G_l$ ([0,1]; none) |
| `uclc_severity_index`† | max of `robust_mad_z` on $\{\max_k\sigma^{(l)}_k\}_l$ (robust z; none) |
| `uclc_u_threshold`† | $u$ used (paper) |
| `uclc_model_fingerprint` | SHA-256 of the inspected `state_dict` |
| `uclc_plot_img` | figure name (only cell 93's on-screen `IMAGE_REGISTRY`) |

Cell 93 casts `uclc_total_suspects_3sigma` to `int`, `uclc_layer_max_name` to `str` (`NaN` → empty).

##### Per-metric documentation (catalogue columns of cell 65)

All data-free; no threshold unless stated; PDF Sec. 18.

- **`uclc_max_absolute`, `uclc_layer_max_name`** (float, str; `_top_uclc_row = _valid_rows.loc[_valid_rows["Max UCLC"].idxmax()]`): local terms compare only within a layer (the shared $\prod_{i<l}\sigma(W^{(i)})$ is ignored), so the cross-layer max is descriptive (saved run: stem `conv1`, not comparable with deep layers). PDF: "Upper bound assoluto massimo della Lipschitz per canale su tutti i layer", "Ranking relativo. Nessuna soglia assoluta nel paper", "Layer da ispezionare prioritariamente" (V1).
- **`uclc_total_suspects_3sigma`, `uclc_pct_suspects_global`, `uclc_u_threshold`** (`_thr = _mean + u_threshold * _std`, `_clp = _finite & (_xf > _thr)`; list in `UCLC/channel`, `uclc_clp_mask`): $u=3$ [P]; non-zero even when clean (any heavy-tailed layer); no clean/backdoor criterion in the paper; $u$ dataset-tuned (Sec. 5.3 "3–4 generalises"; VGG-16 ≈ 9, per 28-10 report); in mostly-dead layers it separates alive from dead. PDF: "Numero di canali con z-MAD > 3σ (μ + 3σ)", "[P] u = 3 è il parametro del paper" (V2).
- **`uclc_max_z_mad`** (`_uclc_agg_max("max_z_mad_alive", …)`; non-`computed` layers ignored, none valid → NaN, `degenerate`): hundreds+ usually mean a tiny MAD; near-dead channels ($\sigma\approx10^{-4}$) pass the dead tolerance and inflate it. PDF: "z-score MAD massimo …", "> 3 = canale candidato anomalo [P]" (V3).
- **`uclc_max_lvr`** (`_uclc_agg_max("lvr_alive", …)`; unbounded, driven by near-zero medians). PDF: "LVR … max/mediana per layer", "Esplora disparità. Soglie ≥ 4.0 NON sono nel paper" (consistent).
- **`uclc_max_gini_index`** (`_uclc_gini`, `_uclc_agg_max("gini_alive", …)`; near-dead-sensitive). PDF: "Indice di Gini massimo tra layer sulle Lipschitz dei canali vivi", "> 0.5 = concentrazione significativa tra canali" (V4; no source found for 0.5).
- **`uclc_global_mean`** (`np.mean(_all_finite)`; mixes layer scales: compare only same architecture/resolution). PDF: "Media globale delle Lipschitz di tutti i canali", "Baseline per confronto run" (consistent).
- **`uclc_severity_index`** (`_sev_z, _sev_info = robust_mad_z(_layer_max_arr)`; not in the paper). PDF: "Indice di severità composto (n_suspects × max_z_mad)" (V5).

**Saved output** (`CLEAN_BASELINE` session, CIFAR-10, ResNet-50 from scratch at 32×32, fingerprint `b096ddbb…`): 53 `Conv2d`, all BN-fused via `torch.fx`; CLP 249 / 26,560 channels (`uclc_pct_suspects_global` = 0.9375%; alive-only 240), mostly `layer3.*.conv3`, `layer4.*`; 417 dead, no dead-majority layer; `uclc_max_absolute` = 3.6575211 (`conv1`); `uclc_max_z_mad` = 1046.32, `uclc_max_lvr` = 1546.89, `uclc_max_gini_index` = 0.9219, all in `layer4.2.conv1` (169 dead, alive median $8.99971\times10^{-5}$: near-dead channels above the $10^{-6}$ tolerance, so these maxima are uncalibrated); `uclc_severity_index` = 6.79999; `uclc_global_mean` not printed.

#### 15.6.2 TAC — Trigger-Activated Change (cell 67)

**Reference.** Zheng et al. Sec. 4.2 (definition; not a defence since it needs the trigger), Fig. 2–3 and Sec. 4.3 (qualitative TAC–UCLC correlation).

$$\mathrm{TAC}^{(l)}_k(D)=\frac{1}{|D|}\sum_{x\in D}\lVert F^{(l)}_k(x)-F^{(l)}_k(\delta(x))\rVert_2,$$

$F^{(l)}_k(x)\in\mathbb{R}^{H_l\times W_l}$ = channel map at the observed point, $\delta$ = trigger of `LazyPoisonedDataset` (cell 10), $D$ = pairs. Observed point: output of the associated BN (fused Conv-BN, before the ReLU; for `bn3`/`downsample.1` of a torchvision Bottleneck also before the residual add), as in Fig. 3; Conv output without BN. Association from `uclc_conv_bn_association` (65), else name rule `_tac_name_bn`.

**Extra quantities.** `TAC_CROSS_LAYER_NORM='rms'` (default): $\mathrm{TAC}^{\text{rms}}_k=\mathrm{TAC}_k/\sqrt{H_lW_l}$ (raw L2 grows with $\sqrt{H_lW_l}$, so within-layer only; `'none'` = raw everywhere). $\mathrm{SE}_k=\sqrt{\hat s^2_k/N}$ (unbiased variance of per-pair norms; `tac_se_layers`, entities). Inactive: $\mathrm{TAC}_k\le\tau_0\max_j\mathrm{TAC}_j$, $\tau_0$ = `TAC_ZERO_REL_TOL` = $10^{-6}$. Exploratory outliers (heuristic, not in the paper): $\mathrm{TAC}_k>\mu_{A}+u\,\sigma_{A}$ on active channels, raw L2, `ddof=0`, $u$ = `TAC_OUTLIER_U` = 3; layers with < 2 active add 0. Z-MAD, LVR on active as in 65.

**Status (12 scalar keys):** no model → `not_run`; `oracle_allowed()` false → `not_applicable` ("the trigger is not known by construction"); `poison_test_dataset` `None`, = clean test set, or without `native_indices` → `not_applicable` (no verifiable 1-to-1 pairs); empty set / no pair processed → `insufficient_data`; $x\equiv\delta(x)$ in all pairs (null trigger) → `degenerate` (`tac_num_samples`, `tac_n_identical_pairs` still recorded); exception → `failed`.

**Data, pairing.** $D$ = `poison_test_dataset` (cells 24/28, `create_poisoned_dataset(..., poisoning_ratio=1.0, is_train=False)`): test images with label ≠ `TARGET_LABEL`, triggered, original label (paper: "test samples"; choice stated in 28-10 report). `_TacPairedDataset`: primary `same_pipeline_without_trigger` (needs `raw_dataset`, `strategy`, `post_transform`/`transform`) replays `LazyPoisonedDataset.__getitem__` without the patch (same raw sample, PIL bilinear resize — `pipeline` → `(pipe_w, pipe_h)`, `scratch` → native size if needed — and post-transform): $x$, $\delta(x)$ differ only by the trigger; fallback `native_indices` from `clean_test_dataset` (suffix `_unverified_root` if roots differ); shape mismatch → error.

**Computation.** Forward hooks: clean pass stores $F(x)$ via `clone()` (an in-place ReLU would overwrite it); triggered pass reduces $\lVert F(\delta(x))-F(x)\rVert_2$ per channel over flattened spatial dims; a module called twice per forward → error. float64 running sums of norms and squares, `torch.inference_mode()`, `num_workers=0`, hooks removed in `finally`, then `check_model_integrity("TAC")`. Parameters: `TAC_BATCH_SIZE` 32 · `TAC_MAX_BATCHES` `None` (early stop) · `TAC_MAX_PAIRS` `None` (subset without replacement, `default_rng(SEED)`) · `TAC_OUTLIER_U` 3.0, `TAC_ZERO_REL_TOL` 1e-6 (`heuristic`) · `TAC_TOPK_PER_LAYER` 10 · `TAC_CROSS_LAYER_NORM` `'rms'`/`'none'`.

**Outputs** (oracle modes only). `tac_change_distribution_<strategy>_<fingerprint[:10]>.png` (box plots, histograms); name in `tac_plot_img`, `TAC_PLOT_IMG_PATH` read by cell 93's on-screen `IMAGE_REGISTRY`. Entities `TAC/layer`, `TAC/channel` (`requires_ground_truth=True`, else dropped by `record_entities`). Globals `tac_all_layers` (raw), `tac_all_layers_rms`, masks, `df_tac`, `TAC_*` provenance.

**RUN_RESULTS keys of cell 67** (`requires_ground_truth=True` via `_tac_rec` → NaN, `not_applicable` outside oracle modes):

| Key | Definition (unit) |
|---|---|
| `tac_max_absolute`†, `tac_layer_max_name`† | $\max_l\max_k$ TAC, comparison basis, RMS default (L2/√(H·W)); its layer |
| `tac_global_mean`† | mean over all channels/layers, comparison basis, inactive included (L2/√(H·W)) |
| `tac_max_raw_l2`, `tac_layer_max_raw_name` | max and layer of raw paper L2 (not comparable across layers) |
| `tac_total_suspects_3sigma`† | $\sum_l$ exploratory outliers (`heuristic`, threshold $u$) |
| `tac_n_inactive_channels` | $\sum_l$ inactive (`heuristic`, 1e-6) |
| `tac_max_z_mad`†, `tac_max_lvr`† | max Z-MAD / LVR over layers, active channels |
| `tac_num_samples`, `tac_n_identical_pairs`, `tac_input_changed_fraction` | pairs processed; identical-input pairs; mean fraction of input elements changed |
| `tac_pairing_mode`, `tac_cross_layer_normalization`, `tac_model_fingerprint`, `tac_plot_img` | provenance strings |

##### Per-metric documentation (catalogue columns of cell 67)

Oracle, `poison_test_dataset` pairs, no threshold unless stated; PDF Sec. 19.

- **`tac_max_absolute`, `tac_layer_max_name`** (`_layer_max_cmp = max(_cmp_all, key=…)`; raw values only in `RUN_RESULTS`): where the trigger acts (mechanism, not detection). Not comparable across resolutions (32 vs 224 px) or patch sizes (5×5 vs 30×30 px); $D$ is a project choice. PDF: "TAC massima assoluta tra tutti i canali e layer", "Ranking. Canali con TAC alta = più sensibili al trigger" (V6).
- **`tac_total_suspects_3sigma`** (`_tac_layer_stats`; list in `tac_outlier_mask`): $u=3$ [H] (`threshold_origin='heuristic'`); flags any skewed layer. PDF: "Canali con z-MAD TAC > 3σ", "[H] Stesso criterio euristico di UCLC" (V7; [H] correct).
- **`tac_max_z_mad`, `tac_max_lvr`** (`_tac_layer_stats` → `max_z_mad_active`, `lvr_active`; no defined layer → NaN, `degenerate`): unbounded, may come from almost-inactive channels. PDF: `tac_max_z_mad` "> 3 = canale candidato anomalo [H]" (not implemented); `tac_max_lvr` "—".
- **`tac_global_mean`** — resolution-, patch- and architecture-dependent. PDF: "Media globale della TAC su tutti i canali", "—" (V6).

**Saved output** (`CLEAN_BASELINE`, CIFAR-10 ResNet-50): "TAC NON CALCOLATA [not_applicable] … in modalita' CLEAN_BASELINE il trigger non e' noto per costruzione"; columns NaN.

#### 15.6.3 UCLC–TAC concordance (cell 69)

**Reference.** Zheng et al. Sec. 4.3 / Fig. 3: per-layer TAC-vs-UCLC scatter (BadNets all-to-one, CIFAR-10), only graphical, no statistic, test or threshold: every statistic here is a notebook addition (header: "descriptive concordance analysis", not a cross-validation).

**Preconditions** (all 15 `_CROSS_KEYS`): `oracle_allowed()` false → `not_applicable`; `uclc_dict` missing/empty → `not_run`; `TAC_AVAILABLE` false or `tac_all_layers` empty → `not_applicable`; UCLC fingerprint ≠ TAC fingerprint (or ≠ `AUDIT_MODEL_FINGERPRINT` if set) → `failed`. Compared layers: in both dicts, same channel count, TAC module = UCLC block. `CROSS_BASIS='alive'` (default) drops UCLC-dead channels (TAC = 0 by construction: they inflate rank correlation); `'all'` (paper's scatter) also reported.

**Per layer.** Pearson $r$, Spearman $\rho$ with p (`scipy.stats.pearsonr`, `spearmanr`), NaN if $n<$ `CROSS_MIN_CHANNELS` (3) or constant:

$$\rho=\mathrm{corr}(\mathrm{rank}(\sigma_{\cdot}),\mathrm{rank}(\mathrm{TAC}_{\cdot})).$$

Bootstrap 95% percentile CI: $B$ = `CROSS_BOOTSTRAP_B` = 1000 channel resamples, `default_rng(SEED)`, NaN if < 90% finite (channels not i.i.d. → descriptive). Holm and BH across layers on Spearman p:

$$\text{Holm: }\tilde p_{(i)}=\max_{j\le i}\min(1,(m-j+1)\,p_{(j)}),\quad \text{BH: }\tilde p_{(i)}=\min_{j\ge i}\min(1,\tfrac{m}{j}\,p_{(j)}).$$

CLP set $U$ (`uclc_clp_mask`, recomputed with `UCLC_U_USED` if missing) vs TAC outliers $T$ (`tac_outlier_mask`): $|U\cap T|$, $|U\cup T|$, $J=|U\cap T|/|U\cup T|$ (NaN if empty union). Top-1 match (UCLC argmax = TAC argmax) only if both maxima unique.

**Aggregates** (method `CROSS_UCLC_TAC`, `requires_ground_truth=True`): `cross_max_spearman`† (largest signed $\rho$), `cross_layer_max_spearman`, `cross_max_spearman_p_holm`† (its Holm p), `cross_max_spearman_ci_low`, `cross_max_spearman_ci_high` (its CI; `not_run` if $B\le0$), `cross_max_abs_spearman`, `cross_median_spearman`, `cross_n_layers_holm_significant` (Holm p < `CROSS_ALPHA`, `heuristic`), `cross_max_spearman_all_channels` (`'all'`), `cross_n_layers_compared`, `cross_n_layers_excluded`, `cross_n_channels_compared`, `cross_total_coincident`† ($\sum_l|U_l\cap T_l|$), `cross_total_top1_matches`, `cross_n_layers_top1_defined`, `cross_basis`, `cross_plot_img`. Parameters: `CROSS_BASIS` `'alive'` (notebook choice) · `CROSS_BOOTSTRAP_B` 1000 (0 disables) · `CROSS_ALPHA` 0.05 (conventional) · `CROSS_MIN_CHANNELS` 3.

**Outputs.** `cross_uclc_tac_<uclc_fingerprint[:10]>.png` (per-layer $\rho$ with CI, "n/d" if undefined, never 0; scatters with a "descrittiva" OLS line), read by cell 93's on-screen `IMAGE_REGISTRY` from `CROSS_UCLC_TAC_PLOT_IMG_PATH` as `cross_val_plot_img` (`RUN_RESULTS`: `cross_plot_img`). Entities `CROSS_UCLC_TAC/layer` (ρ, p, Holm, BH, CI, n, Jaccard, top-1), `CROSS_UCLC_TAC/channel` (CLP ∩ TAC outliers: inspection priority); global `df_corr`. **Caveat** (28-10 report): untrained ResNets on random inputs give $\rho\approx0.95$–$0.99$ per layer (generic channel gain; PDF Sec. 20 agrees); p-values assume independent channels (unverified).

##### Per-metric documentation (catalogue columns of cell 69)

Oracle; PDF Sec. 20.

- **`cross_max_spearman`, `cross_max_spearman_p_holm`** (`_corr`, `_p_holm`; per-layer in `df_corr`/entities): tests Sec. 4.3; high = consistent with the paper, proves nothing; Holm p < 0.05 holds only under independence (α only feeds `cross_n_layers_holm_significant`, [H]); selection effect over many layers, partly handled by Holm; p is that of the signed-max layer, not of the largest $|\rho|$. PDF: "Massima correlazione di Spearman UCLC vs TAC tra layer", "Descrittivo. Su reti casuali ρ ≈ 0.95–0.99 — alta concordanza non implica backdoor"; "p-value Holm corretto … < 0.05 dopo Holm = correlazione significativa" (V8).
- **`cross_total_coincident`** (int; channels = `CROSS_UCLC_TAC/channel`): top inspection priority; 0 possible with high $\rho$; `threshold=u`, `threshold_origin="paper:… Alg. 1 (lato UCLC); heuristic (lato TAC)"`. PDF: "Numero di canali coincidenti nel top-k di UCLC e TAC" (V9).

**Saved output** (`CLEAN_BASELINE`): "CONCORDANZA NON CALCOLATA [not_applicable]: richiede TAC (trigger noto)"; columns NaN.

### 15.7 Latent-space forensics: FCT, Activation Clustering, Spectral Signatures, Cross-Latent

Cells 71/73/75: published detectors of poisoned **training samples** on the penultimate representation of the *observed training set*; 77 compares their per-sample scores. Detection is mode-independent and attack-agnostic; ground truth only in `requires_ground_truth=True` keys (§15.1).

| Method | Cell | Section key | Unit | Catalogue cols |
|---|---|---|---|---|
| FCT | 71 | `FCT` | sample | 4 (all oracle) |
| Activation Clustering (AC) | 73 | `ACTIVATION_CLUSTERING` | class, sample | 7 (4 blind, 3 oracle) |
| Spectral Signatures (SS) | 75 | `SPECTRAL_SIGNATURES` | class, sample | 5 (3 blind, 2 oracle) |
| Cross-Latent (no paper, local ensemble) | 77 | `CROSS_LATENT` | sample, group | 6 (1 blind, 1 removed, 4 oracle) |

Gating (cell 3): all four run in `BLIND_AUDIT`, `CLEAN_BASELINE`, `ATTACKER_MODEL_LEVEL`, `FULL_PIPELINE_LEGACY`; `MODEL_ONLY` → 71/77 `not_run`, 73/75 `not_applicable`; `ATTACKER_IMAGE_LEVEL`, `DATASET_ONLY` → all `not_run`. Cell 3 lists `FCT` under `BLIND_AUDIT` (28-10 report says otherwise: outdated). Unlike 65–69, skipped cells record a status.

#### 15.7.0 Shared conventions

**Observed training set** (input of all three Alg. 1), resolved by `fct_resolve_observed_train_set` (71, reused by 77), `_ac_resolve_observed_dataset` (73), `_ss_resolve_observed_dataset` (75): (1) `AC_SS_AUDIT_DATASET` if set; (2) model trained here → `current_train_dataset` (cell 22, realigned after the grid search to the selected `best_train_dataset`): poisoned `ConcatDataset` in attacker modes, clean 80% `Subset` in `CLEAN_BASELINE`; "trained here" = `USE_IMPORTED_MODEL == False` plus `AUDIT_MODEL_SOURCE` starting with `training:` (cell 24) in 73/75, or `EXECUTION_MODE ∈ {ATTACKER_MODEL_LEVEL, CLEAN_BASELINE, FULL_PIPELINE_LEGACY}` in 71/77; (3) else (imported model, `BLIND_AUDIT`) `raw_train_dataset` in a `TransformWrapper` with the eval transform (`transform_pipeline` or `transform_scratch_test`), cached in `_AC_SS_PROVIDED_VIEW` so all four cells share the same object (the latent cache and 77's checks need it); 73/75 warn it may not be the training set; (4) 71 only: `clean_train_dataset`; (5) none → `not_applicable`. Transforms are deterministic (cell 5: `transform_scratch = transform_scratch_test`; `transform_pipeline` only resizes/normalises): no augmentation.

**Representation** $f(x)\in\mathbb{R}^d$ = **input of the last `nn.Linear`** (FCT pre-hook; AC/SS hook): pooled last stage of torchvision ResNets, $d=2048$ (ResNet-50), $512$ (ResNet-18); `AC_LAYER`/`SPECTRAL_LAYER` select another module's output (pooled if 4-D). **Latent cache** `AC_SS_LATENT_CACHE` (one slot; key: model fingerprint, `id(dataset)`, `len(dataset)`, layer, SHA-1 of indices, AMP flag, resolution; holds features, labels, predictions, ids): 75 reuses 73's features; off with `AC_SS_USE_CACHE=False`; CIFAR-10/ResNet-50: $40{,}000\times2{,}048$ float32 ≈ 312.5 MiB. **Oracle ground truth:** poisoned iff from a `LazyPoisonedDataset` component (via `ConcatDataset`/`Subset`): `fct_oracle_poison_flags` (71, 77), `_ac_ground_truth_flags` (73), `_ss_ground_truth_flags` (75); only if `oracle_allowed()`, never feeding scores, thresholds or partitions (73/75 collate passes only (image, label)).

**Paper assumptions vs attack.** Default (cell 10): dirty-label "replacement", rate 0.07, target 1; `create_poisoned_dataset` poisons `int(len(clean_dataset) × 0.07)` non-target samples relabelled to the target. CIFAR-10 (40,000 train, 4,000/class), computed not measured:

| Quantity | Value | Consequence |
|---|---|---|
| Poisoned | $\lfloor0.07\cdot40{,}000\rfloor=2{,}800$ | — |
| Target label | $4{,}000+2{,}800=6{,}800$ | within-label poison ≈ 0.412 |
| AC size prior | 0.35 (`AC_SIZE_THRESHOLD`) | an isolated poison cluster (0.41) exceeds it: size/joint flags cannot fire (paper assumes < half a label) |
| SS ε | 0.10 | 0.41 > ε; budget $\lceil1.5\cdot0.10\cdot6{,}800\rceil$ = 1,020 (1,021 in code, §15.7.3) → recall ≤ 1,021/2,800 ≈ 0.365 |
| FCT $\alpha_p$ | 0.05 of the whole set | $\lvert\hat D_p\rvert=2{,}000<2{,}800$ → recall ≤ 0.714 |

GTSRB: within-label fraction can exceed 0.5 depending on target-class size (28-10 report: ≈ 60% for its configuration; not re-derived for target 1), breaking AC's "less than half" and Tran's $\varepsilon<1/2$ (Def. 3.1). Clean-label: $\lfloor0.07\cdot n_{\text{target}}\rfloor$ target images (≈ 7% of the label), but AC/SS target label-flipped samples and FCT App. A.1 reports clean-label failure without the fine-tuning the notebook omits.

#### 15.7.1 FCT — Feature Consistency towards Transformations (cell 71)

**Reference.** Chen, Wu, Wang, NeurIPS 2022: Eq. (1), Sec. 3.2 ($\Delta_{\text{trans}}$); Sample-Distinguishment (SD), Alg. 1 (App. A.1); $\alpha_c=0.20$, $\alpha_p=0.05$ (Sec. 4.1 / App. C.5); $\tau$ = "Rotate" + "Affine" (App. C.5). Code `SCLBD/Effective_backdoor_defense`. The cell header corrects the historical README's attribution to Hayase et al. (SPECTRE).

> **Code version.** Final 30-10 cell 71 (revised while writing this README, then spliced in); its saved output is from an earlier version.

$$\Delta_{\text{trans}}(x)=\lVert f(x)-f(\tau(x))\rVert_2^2=\sum_{j=1}^{d}(f_j(x)-f_j(\tau(x)))^2,$$

$f$ = audit model's penultimate representation (the paper's model trained on the untrusted set), $\tau$ random per sample. Official code averages over $d$ (scale × $1/d$; ranking, partition unchanged).

**$\tau$** (`fct_draw_tau_params`, `fct_apply_tau`): per sample $u_\theta,u_x,u_y\sim\mathcal{U}(-1,1)$ from a `torch.Generator` seeded `FCT_SEED` (batch-size independent); $\theta=u_\theta R$, $R$ = `FCT_ROTATION_DEG`; $t_x=\mathrm{round}(u_x T W)$, $t_y=\mathrm{round}(u_y T H)$, $T$ = `FCT_TRANSLATE_FRAC`. Input de-normalised to $[0,1]$ (`get_model_eval_context` mean/std) and clamped; one `F.affine_grid`/`F.grid_sample` call (`mode='nearest'`, `padding_mode='zeros'`, `align_corners=False`) rotates about the centre and shifts by $(t_x,t_y)$ px (black fill); then re-normalised. Per the header = official `RandomRotation(180)` + `RandomAffine(degrees=0, translate=(0.2, 0.2))` (NEAREST/fill-0); valid for square inputs (always). The grid rotates opposite to `torchvision.transforms.functional.rotate`: same distribution ($\theta$ symmetric), different realisations.

**SD partition** (`fct_sd_partition`, Alg. 1 lines 7–17, indices as `calculate_gamma.py`), $S'$ = $n$ finite scores ascending, 0-based:

$$k_c=\lfloor\alpha_c n\rfloor,\quad k_p=\max(1,\lfloor\alpha_p n\rfloor),\quad \gamma_c=S'[\min(k_c,n-1)],\quad \gamma_p=S'[\max(0,n-k_p)],$$

$$\hat D_c=\{x:\Delta\le\gamma_c\},\quad \hat D_p=\{x:\Delta\ge\gamma_p\}\setminus\hat D_c,\quad \hat D_u=\text{rest}.$$

No ties: $|\hat D_c|=\lfloor\alpha_c n\rfloor+1$, $|\hat D_p|=\lfloor\alpha_p n\rfloor$, by construction even when clean (inspection list, not evidence). Needs $0<\alpha_c,\alpha_p<1$, $\alpha_c+\alpha_p\le1$ (else error); < $\max(2,\lceil1/\min(\alpha_c,\alpha_p)\rceil)=20$ finite scores → `insufficient_data`.

**`fct_compute_scores` (final).** *Selection* `fct_select_sample_ids(n_total, max_samples, seed)`: sorted draw without replacement (`np.random.default_rng(seed)`) if `max_samples` < size, honouring `FCT_MAX_SAMPLES` (71), `CROSS_LATENT_MAX_SAMPLES`/run-time cap (77); ids index the given dataset. *Reading* `dataset[i]` (respects indices, transforms, observed labels of any `Subset`/wrapper); threaded (`FCT_IO_WORKERS`) only for `Subset`/`SubsetAttributeWrapper`/`TransformWrapper`/`ConcatDataset` chains ending in `FastCSVDataset` (same transforms, same order); others (e.g. `LazyPoisonedDataset`) in the main thread; non-tensors get the context transform; wrong resolution → bilinear + warning (`n_resized`). *RAM cache* `_FCT_RAM_CACHE` (one slot; key: signature of the dataset and nested wrappers — type, `id`, length, `transform`/`post_transform` ids, through `raw_dataset`/`datasets` — resolution, mean/std, SHA-1 of indices, `weakref` identity): only if $m\cdot C\cdot\text{res}^2\cdot4$ B ≤ `FCT_RAM_CACHE_MAX_GB` (0 = never) and ≤ half the free RAM (`psutil`), else streamed (same scores); cleared by another dataset or `fct_clear_ram_cache()`. *Forward* `eval()`, `torch.no_grad()`, $\tau$ in float32 on device, fp16 `torch.amp.autocast` CUDA only, float32 features before squaring, pre-hook removed in `finally`, `preserve_model_state`, `check_model_integrity("FCT")`. *Returns* scores, observed labels, `preds`, optional float32 `features` (for 77), `n_outputs`, `n_total`, `n_resized`, `n_direct`, `status` (`empty`), `input_mode` (`stream`/`stream+cache`/`cache_reuse`).

Parameters: `FCT_ALPHA_C` 0.20, `FCT_ALPHA_P` 0.05 ([P] Sec. 4.1 / App. C.5) · `FCT_ROTATION_DEG` 180.0, `FCT_TRANSLATE_FRAC` 0.2 ([P] App. C.5 / official code) · `FCT_BATCH_SIZE` 256 · `FCT_MAX_SAMPLES` `None` (all, as Alg. 1) · `FCT_RAM_CACHE_MAX_GB` 4.0 · `FCT_IO_WORKERS` 16 · `FCT_SEED` `SEED` (42) · `FCT_GALLERY_K` 8.

**Deviations** (= 28-10 report): converged audit model, not a 2-epoch one; no $\mathcal{L}_{\text{intra}}$ fine-tuning of Alg. 2 (model must stay unchanged; without it clean-label is not separated, App. A.1); per-sample seeded $\tau$; summed $\Delta$.

**Oracle keys** (`fct_oracle_poison_flags`, `requires_ground_truth=True`; $P$/$C$ = poisoned/clean finite scores): `fct_n_poison_gt` $|P|$; `fct_clean_mean`, `fct_clean_std`, `fct_poison_mean`, `fct_poison_std` (mean, std `ddof=0` of $\Delta$ on $C$ / $P$); `fct_sensitivity_ratio` $\bar\Delta_P/\bar\Delta_C$ (`degenerate` if $\bar\Delta_C\le0$); `fct_auc_roc` (`roc_auc_score`); `fct_optimal_threshold` (max Youden $J=\text{TPR}-\text{FPR}$, `threshold_origin='calibrated:Youden'`, post hoc, evaluation only); `fct_clean_precision_dc` $|\hat D_c\cap C|/|\hat D_c|$; `fct_poison_precision_dp` $|\hat D_p\cap P|/|\hat D_p|$; `fct_poison_recall_dp` $|\hat D_p\cap P|/|P|$. Without both classes all but `fct_n_poison_gt` and clean mean/std are `not_applicable`. **Blind:** `fct_n_samples`, `fct_score_mean`, `fct_score_median`, `fct_alpha_c_threshold` ($\gamma_c$), `fct_alpha_p_threshold` ($\gamma_p$; both `threshold` = $\alpha$, `threshold_origin='paper:Chen2022 Alg.1 r.8; ac/ap di Sez. 4.1'`); file key `fct_plot_img`. Catalogue: four oracle keys only.

**Outputs.** `fct_sample_scores_<strategy>.csv` (`sample_id`, `observed_label`, `class_name`, `pred`, `fct_score`, `rank` (1 = largest $\Delta$), `partition` `D_c`/`D_u`/`D_p`/`n/d`, + `oracle_is_poison` if oracle); `fct_consistency_distribution_<strategy>.png` (histogram, ROC if oracle else CDF, per-class mean) and gallery `fct_top_sensitive_<strategy>.png` (`FCT_GALLERY_K` largest; GT tag if oracle), via `register_artifact` (cell 93's on-screen `IMAGE_REGISTRY` lists `FCT_PLOT_IMG_PATH`, not the gallery). Globals `FCT_SAMPLE_TABLE`, `FCT_CLASS_TABLE` (per class n, mean/median $\Delta$, count/share in $\hat D_p$, $\hat D_c$, rank of the $\hat D_p$ share; not printed), `FCT_OBSERVED_TRAIN_SET`, `FCT_RUN_INFO`, `fct_*` functions (outside the gate, for 77). The 30-10 cell records no entities and **no** `provenance_caption` (28-10 report describes `FCT/sample`, `FCT/class` entities and captions). It deletes stale `compute_fct_class_consistency` / `compute_fct_hayase` and all `_CACHED_RAM_TENSORS_*` of the old cache (keyed only by `len(dataset)` and resolution: equal-length datasets could collide).

##### Per-metric documentation (catalogue columns of cell 71)

Oracle, observed training set (or `FCT_MAX_SAMPLES` subset), no threshold in the code; PDF Sec. 21.

- **`fct_clean_mean`, `fct_poison_mean`** (oracle block after `fct_sd_partition`): $\bar\Delta_C=\frac{1}{|C|}\sum_{x\in C}\Delta_{\text{trans}}(x)$, $\bar\Delta_P$ likewise; premise $\bar\Delta_P>\bar\Delta_C$ (Eq. (1)). Not comparable across architectures ($d$ 512 vs 2048) or resolutions; $C\gg P$, so $\bar\Delta_C$ mixes clean classes of varying sensitivity. PDF: "Media Δtrans dei campioni puliti" ("Baseline. Campioni avvelenati hanno Δtrans > campioni puliti"), "Media Δtrans dei campioni avvelenati 🔒" ("Deve essere > fct_clean_mean per un attacco rilevabile") (V10).
- **`fct_sensitivity_ratio`** — > 1 = poisoned more sensitive; tail-sensitive, ignores overlap (use with `fct_auc_roc`). PDF: "> 1 = campioni avvelenati più sensibili alla trasformazione" (consistent).
- **`fct_auc_roc`** — $\mathrm{AUC}=\Pr(\Delta(x_P)>\Delta(x_C))$ (`sklearn.metrics.roc_auc_score`, ties ½): base-rate and $\alpha$-free; variance grows for small $|P|$; on the training set that fitted the model; silent on $\hat D_p$ size (`fct_poison_recall_dp`, not in the catalogue). PDF: "> 0.7 = buon detector. Solo valutazione oracle" (V19).

**Saved output** (`CLEAN_BASELINE` session; earlier cell-71 version): 40,000 samples (`current_train_dataset`), $\tau$ = ±180° + 0.2, seed 42; median / mean $\Delta$ = 184.808 / 205.024; $\gamma_c$ = 93.5895 (8,001 in $\hat D_c$), $\gamma_p$ = 441.588 (2,000 in $\hat D_p$), 29,999 in $\hat D_u$ (= $\lfloor\alpha_c n\rfloor+1$, $\lfloor\alpha_p n\rfloor$); per-class table (no longer printed): $\hat D_p$ share 12.18% (horse) to 0.15% (frog), frog 59.8% in $\hat D_c$. Catalogue columns NaN.

#### 15.7.2 Activation Clustering (cell 73)

**Reference.** Chen et al., arXiv:1811.03728 (CEUR-WS Vol-2301, SafeAI@AAAI 2019); per 28-10 report: Sec. 5 / Alg. 1 (last hidden layer, by label), Sec. 5 (ICA, k-means $k=2$, exclusionary reclassification / relative size / silhouette), Sec. 6 (10 independent components), Sec. 5 / 6.3 ("a threshold between .10 and .15 is reasonable"). Reference implementation IBM ART (`ActivationDefence`, `ClusteringAnalyzer`).

**Per class** (`_ac_analyze_class`), $X_y\in\mathbb{R}^{n_y\times d}$ by observed label (`AC_SEGMENT_BY='prediction'` = literal Alg. 1):

1. $n_y<$ `AC_MIN_SAMPLES_PER_CLASS` → `insufficient_data`; non-finite/zero variance → `degenerate`.
2. Float32 SVD of centred $X_y$ → rank, explained variance (PCA diagnostic):

   $$p=\min(\texttt{AC\_N\_COMPONENTS},\,d,\,n_y-1,\,\mathrm{rank}),\quad \text{var}_\text{expl}=\frac{\sum_{i\le p}s_i^2}{\sum_i s_i^2}.$$

3. $Z_y=\mathrm{FastICA}_p(X_y)$, `whiten='unit-variance'`, `max_iter=1000`, `tol=0.005`, `random_state=SEED`; convergence warnings in the class note; no PCA fallback.
4. `KMeans(n_clusters=2, init='k-means++', n_init=15, random_state=SEED)`; empty cluster → `degenerate`.
5. $C_{\min}$/$C_{\max}$ smaller/larger cluster, centroids $\mu_{\min},\mu_{\max}$; silhouette in ICA space (sklearn, optional `AC_SILHOUETTE_SAMPLE_SIZE`); $m_i>0$ iff $i\in C_{\min}$:

   $$s_y=\mathrm{silhouette}(Z_y,\text{labels}),\quad r_y=\frac{|C_{\min}|}{n_y}\in(0,0.5],\quad q_y=\frac{|C_{\min}|}{|C_{\max}|},\quad m_i=\lVert z_i-\mu_{\max}\rVert-\lVert z_i-\mu_{\min}\rVert.$$

6. Flags (paper/ART): $s_y\ge$ `AC_SILHOUETTE_THRESHOLD`; $r_y\le$ `AC_SIZE_THRESHOLD`; joint = both (ART `analyze_by_silhouette_score`).
7. Anomaly index (exploratory, not in the paper): `robust_mad_z` of computed silhouettes (≥ 3 classes).

**Exclusionary Reclassification** (recommended in Sec. 6.3) is **not implemented** (one retraining per cluster): a ranking, not a verdict. `get_audit_model()`, `preserve_model_state`, `check_model_integrity("ACTIVATION_CLUSTERING")`; batch `AC_BATCH_SIZE` else 128 pipeline / 256 scratch; resolution ≠ model's → `failed` (no silent interpolation); `AC_MAX_SAMPLES` = stratified sample (`targets`, `default_rng(SEED)`).

Parameters: `AC_N_COMPONENTS` 10 ([P] Sec. 6; 6/10/14 similar) · `AC_ICA_MAX_ITER`, `AC_ICA_TOL` 1000, 0.005 (ART defaults) · `AC_KMEANS_N_INIT` 15 · `AC_MIN_SAMPLES_PER_CLASS` 50 (heuristic, ≥ 5 samples per ICA dimension) · `AC_SILHOUETTE_THRESHOLD` 0.10 ([P] Sec. 5 / 6.3, empirical .10–.15) · `AC_SIZE_THRESHOLD` 0.35 (paper's $p$ = defender prior, Sec. 5; value = ART default) · `AC_SEGMENT_BY` `'label'` (Sec. 5 text / ART) · `AC_USE_AMP` `False` · `AC_LAYER`, `AC_MAX_SAMPLES` (all), `AC_BATCH_SIZE`, `AC_SILHOUETTE_SAMPLE_SIZE` `None` · `AC_ENTITY_TOP_PER_CLASS` 100, `AC_PREVIEW_N` 16, `AC_SS_USE_CACHE` `True`.

**RUN_RESULTS keys** (method `ACTIVATION_CLUSTERING`):

| Key | Definition |
|---|---|
| `ac_top_suspect_class`†, `ac_top_suspect_name` | $\arg\max_y s_y$ over computed classes; name |
| `ac_max_silhouette`† | $s_{y^\*}$ (threshold 0.10, `paper:Chen2018 Sez.5/6.3`) |
| `ac_top_suspect_relative_size`† | $r_{y^\*}$ (threshold 0.35, paper prior / ART default) |
| `ac_max_anomaly_index`† | $\max_y z_y$ (status from `robust_mad_z`) |
| `ac_global_median_silhouette`; `ac_n_classes_analyzed`, `ac_n_classes_insufficient`; `ac_n_flag_silhouette`, `ac_n_flag_relative_size`, `ac_n_flag_joint` | median $s_y$; coverage; classes per flag |
| 🔒 `ac_target_silhouette`†, `ac_target_anomaly_index`†, `ac_target_cluster_ratio`† ($q_t$), `ac_target_relative_size` ($r_t$) | for `TARGET_LABEL` |
| 🔒 `ac_eval_target_poison_fraction`, `ac_eval_target_minor_recall`, `ac_eval_target_minor_precision`, `ac_eval_target_split_accuracy` | target: poison fraction, recall/precision of $C_{\min}$, $\max(\mathrm{acc}(C_{\min}{=}P),\mathrm{acc}(C_{\max}{=}P))$ |
| 🔒 `ac_eval_flagged_recall`, `ac_eval_flagged_precision` | poison in minority clusters of joint-flagged classes |

Failure → all keys `failed`; stale figure paths and the removed key `ac_suspected_backdoor` cleared.

**Outputs.** `activation_clustering_<strategy>.png` (≥ 2 classes) and preview `activation_clustering_preview_<strategy>_class_<c>.png` (top-silhouette class, minority vs majority; [P]/[C] tags if oracle); `activation_clustering_samples_<strategy>.csv`: `sample_id`, `label`, `pred`, `class_segment`, `cluster`, `in_minor_cluster`, `margin`, `dist_major`, `dist_minor`, + `gt_poison_oracle` if oracle. Entities `ACTIVATION_CLUSTERING/class`, `ACTIVATION_CLUSTERING/sample` (top `AC_ENTITY_TOP_PER_CLASS` minority by margin), `ACTIVATION_CLUSTERING_EVAL/class` (oracle). Globals `df_ac`/`ac_df`, `df_ac_samples`, `ac_class_results`, `AC_PARAMS`, `AC_AUDIT_DATASET*`.

##### Per-metric documentation (catalogue columns of cell 73)

`_ac_analyze_class`, `_ac_main` on the observed training set; PDF Sec. 22.

- **`ac_top_suspect_class`** (int), **`ac_max_silhouette`** — $s=\frac{1}{n}\sum_i\frac{b_i-a_i}{\max(a_i,b_i)}\in[-1,1]$ in ICA space ($a_i$ intra-, $b_i$ other-cluster mean distance); the paper reports ≥ .10–.15 for poisoned labels; blind, 0.10 [P]. Per class (within-class poison fraction matters, §15.7.0); thresholds empirical (MNIST, LISA, Rotten Tomatoes), uncalibrated for ResNets, CIFAR/GTSRB; FastICA may not converge (5/10 classes in the saved run); natural multi-modal classes split too; clean-label not covered. PDF: `ac_top_suspect_class` "ID della classe con il massimo anomaly index AC"; `ac_max_silhouette` "> 0 = cluster separati; il paper usa silhouette alta come criterio" (V11).
- **`ac_top_suspect_relative_size`** — paper: a cluster with ≤ $p$% of the label is suspicious ($p$ = defender's prior); clean labels split ≈ 50/50 (70/30 worst). Fails when the within-label fraction exceeds the prior (§15.7.0). Blind; 0.35 ([P] concept, Sec. 5; ART value). PDF: "Dimensione relativa del cluster minoritario per la classe sospetta", "< 0.50 = criterio del paper" (V14).
- **`ac_max_anomaly_index`** — NaN: `insufficient_data` (< 3 classes), `degenerate` (MAD = 0). Blind, no threshold, uncalibrated: with small MAD it explodes even when no class meets the paper threshold. PDF: "Massimo anomaly index AC tra tutte le classi", "[P] Chen et al.: cluster minoritario < 50% + silhouette alta = sospetto" (V12).
- **`ac_target_silhouette`, `ac_target_anomaly_index`, `ac_target_cluster_ratio`** — $s_t$, $z_t$, $q_t$ of `TARGET_LABEL`; oracle (NaN, `not_applicable` outside attacker modes or if the target is not computed), no threshold; if poison is the label majority (GTSRB possible), $C_{\min}$ is the clean part. PDF: `ac_target_cluster_ratio` "Dimensione relativa del cluster minoritario per la classe target", "[P] < 0.50 = cluster minoritario presente → sospetto" (V13).

**Saved output** (`CLEAN_BASELINE` session): 40,000 samples (`current_train_dataset`), 40,000 × 2048 from the input of `fc`, by label, 10/10 classes. Median silhouette 0.0728 (MAD 0.0040); top class 8 (*ship*): 0.0981, anomaly index +4.30, relative size 0.1465. None ≥ 0.10; size ≤ 0.35: *airplane* 0.2213, *ship* 0.1465; no joint flag. FastICA unconverged for classes 0, 3, 4, 5, 7. The uncalibrated index reaches +4.30 on a clean model. Target keys NaN.

#### 15.7.3 Spectral Signatures (cell 75)

**Reference.** Tran, Li, Madry, NeurIPS 2018: Alg. 1 (Sec. 2.2–3); Def. 3.1 / Lemma 3.1 ($0<\varepsilon<1/2$); Sec. 4.1 ("second to last residual unit"); Tab. 2 ($\varepsilon$ = 5%, 10% of the label). No threshold on $\sigma_1/\sigma_2$ (28-10 report).

**Algorithm 1** (per observed label, `_ss_analyze_class`; $R\in\mathbb{R}^{n_y\times d}$ float64):

$$\hat R=\frac{1}{n_y}\sum_i R_i,\quad M=R-\mathbf{1}\hat R^\top,\quad M=U\Sigma V^\top,\quad v=V_{:,1},\quad \tau_i=((R_i-\hat R)\cdot v)^2,$$

$$k_y=\min(n_y-1,\ \max(1,\lceil1.5\,\varepsilon\,n_y\rceil)),\quad \text{candidates}=\text{top-}k_y\text{ samples by }\tau_i.$$

$n_y<$ `SPECTRAL_MIN_SAMPLES_PER_CLASS` → `insufficient_data`; $\sigma_1=0$ or non-finite → `degenerate`; $n_y<d$ → note (reduced-rank covariance). **No removal/retraining** (lines 10–11 skipped): candidates only exported. $\varepsilon$ = `SPECTRAL_EPSILON` (alias `SPECTRAL_EXPECTED_CONTAMINATION`) ∈ $(0,0.5)$ else `ValueError` → `failed`; a declared upper bound, never derived from the poison rate. **Rounding (fixed on 30-10):** `1.5*0.1*4000` = `600.0000000000001`, so `math.ceil` gave 601 (saved run: 601 per CIFAR-10 class, 6,010 total); a `1e-9` tolerance subtracted before `math.ceil` now gives 600 (6,000).

**Exploratory** (not in the paper): gap $g_y=\sigma_1/\sigma_2$, NaN if $\sigma_2\le\sigma_1\max(n_y,d)\,\epsilon_{\text{mach}}$; anomaly index $\max_y\frac{g_y-\mathrm{med}(g)}{1.4826\,\mathrm{MAD}(g)}$ (`robust_mad_z`); outlier % $=100\cdot\mathrm{mean}(|z^{\text{MAD}}(Mv)|>$ `SPECTRAL_OUTLIER_Z`$)$ on the signed projection $(R_i-\hat R)\cdot v$, $\varepsilon$-independent. Per class also: cutoff $\tau_{(k)}$, mean and 95th percentile of $\tau$.

Parameters: `SPECTRAL_EPSILON` 0.10 (declared bound; max of Tab. 2) · removal factor 1.5 fixed ([P] Alg. 1) · `SPECTRAL_MIN_SAMPLES_PER_CLASS` 50 (heuristic) · `SPECTRAL_OUTLIER_Z` 3.0 (heuristic, outlier % only) · `SPECTRAL_USE_AMP` `False` · `SPECTRAL_LAYER`, `SPECTRAL_MAX_SAMPLES`, `SPECTRAL_BATCH_SIZE` `None` (batch 128 pipeline / 256 scratch) · `SPECTRAL_ENTITY_TOP_PER_CLASS`, `SPECTRAL_GALLERY_N` = 100, 16.

**Deviation.** Last-linear-layer input, not the "second to last residual unit" (Sec. 4.1; the paper says many later layers work); `SPECTRAL_LAYER` (e.g. `layer4.0`, pooled) changes it.

**RUN_RESULTS keys** (method `SPECTRAL_SIGNATURES`):

| Key | Definition |
|---|---|
| `spectral_suspect_class`†, `spectral_suspect_name` | $\arg\max_y g_y$, finite gaps |
| `spectral_max_spectral_gap` | $\max_y g_y$ (no threshold) |
| `spectral_max_anomaly_index`† | $\max_y z(g_y)$ |
| `spectral_max_outliers_pct`† | $\max_y$ outlier % (threshold 3, `heuristic`) |
| `spectral_epsilon`; `spectral_n_removal_candidates`; `spectral_n_classes_analyzed`, `spectral_n_classes_insufficient` | declared $\varepsilon$ (not a measurement); $\sum_y k_y$; coverage |
| 🔒 `spectral_detection_recall`, `spectral_detection_precision` | poison among all candidates |
| 🔒 `spectral_target_outliers_pct`†, `spectral_target_anomaly_index`†, `spectral_target_spectral_gap` | for `TARGET_LABEL` |
| 🔒 `spectral_eval_target_poison_fraction`, `spectral_eval_target_recall` | true poison fraction, recall@$k_t$ in target |

**Outputs.** `spectral_signatures_<strategy>.png` (gaps, $\tau_i$ histogram with $k$ cutoff; target/GT only if oracle); gallery `spectral_signatures_topk_<strategy>_class_<c>.png` (top `SPECTRAL_GALLERY_N` by $\tau$; `SPECTRAL_VIS_IMG_PATH`, shown by cell 93 as `spectral_vis_img`); `spectral_signatures_samples_<strategy>.csv`: `sample_id`, `label`, `pred`, `proj_v1`, `tau`, `z_proj`, `rank_in_class`, `removal_candidate`, + `gt_poison_oracle` if oracle. Entities `SPECTRAL_SIGNATURES/class`, `SPECTRAL_SIGNATURES/sample` (candidates, ≤ 100/class), `SPECTRAL_SIGNATURES_EVAL/class` (oracle). Globals `df_spec`/`spectral_df`, `df_spec_samples`, `spectral_class_results`, `SPECTRAL_PARAMS`, `SPECTRAL_AUDIT_DATASET*`.

##### Per-metric documentation (catalogue columns of cell 75)

PDF Sec. 23.

- **`spectral_suspect_class`** (int) — $\arg\max_y\sigma_1(M_y)/\sigma_2(M_y)$; exploratory (motivated only qualitatively, Tab. 1); clean classes already reach 1.29–1.87 (saved run); depends on $n_y$ and spread. No threshold (old σ₁/σ₂ ≥ 1.40 rule removed; Metrichescelte p. 17: not in Tran et al.). PDF: "ID della classe con max outliers% nel ranking spettrale" (V15).
- **`spectral_max_anomaly_index`** — finite gaps only; no threshold (old "anomaly index ≥ 2 with certainty" removed). PDF: "Massimo anomaly index spettrale tra classi" (consistent).
- **`spectral_max_outliers_pct`** — blind; 3 [H]; its class may differ from `spectral_suspect_class`. PDF: "% di campioni candidati (top 1.5·ε) nella classe più anomala", "[P] ε = 0.10: candidati = top 15% dei campioni per classe" (V16; the ≈ 15% candidate share is not exported).
- **`spectral_target_outliers_pct`, `spectral_target_anomaly_index`** — same for `TARGET_LABEL`; 3 [H] for the %, none for the index. PDF: "% di campioni target nel top 1.5·ε 🔒", "Atteso ~15% se ε=0.10; molto > 15% = sospetto" (V16; $k_t/n_t\approx1.5\varepsilon$ by construction).

**Saved output** (`CLEAN_BASELINE` session): 40,000 / 40,000, features from the AC cache (0.0 s), ε = 0.100; $\sigma_1/\sigma_2$ 1.292 (*deer*) to 1.873 (*ship*); `spectral_suspect_class` = 8 (*ship*), `spectral_max_anomaly_index` = +0.72 (same); `spectral_max_outliers_pct` = 1.43 (*bird*); 601/class, 6,010 total (pre-fix). Target/oracle keys NaN. *Ship* is also AC's top class.

#### 15.7.4 Cross-Latent concordance dashboard (cell 77)

**Nature.** **Not a published method, not a detector** (header: experimental concordance dashboard). Same observed training samples, grouped by observed label: (1) FCT $\Delta_{\text{trans}}$ (`fct_compute_scores`, 71); (2) AC margin $m_i$ to the minority 2-means cluster in 10-component FastICA (local adaptation; the paper uses membership); (3) SS $\tau_i=((R_i-\hat R)\cdot v_1)^2$. Rank correlations, consensus ranking, oracle-only AUC and TP/FP rates; no verdict.

**Procedure.**

1. `fct_resolve_observed_train_set`, then `fct_compute_scores(..., max_samples=CROSS_LATENT_MAX_SAMPLES, seed=FCT_SEED, return_features=True)` with 71's $\tau$ ($\Delta$ = 71's for equal seed/samples), giving features, labels, predictions for the same `sample_ids`.
2. Groups: labels (`CROSS_LATENT_GROUP_BY='label'`) or predictions (`'pred'`).
3. `cl_class_scores` per group with $n\ge$ `CROSS_LATENT_MIN_CLASS_N` (else NaN, `insufficient_data`): SS via SVD of centred features ($\tau$, $\sigma_1/\sigma_2$); AC via FastICA ($\min(10,n-1,d)$ components, `AC_PARAMS` settings; PCA fallback on exception, recorded in `decomp`, absent in 73), KMeans(2), margin to the smaller cluster; empty or equal-sized clusters → `degenerate`.
4. Within-group percentile ranks $\mathrm{pr}(s_i)=\mathrm{rank}(s_i)/n_g\in(0,1]$ (average ties).
5. On valid samples (all three finite; consensus rank by decreasing $c_i$):

   $$c_i=\tfrac13(\mathrm{pr}^{\text{FCT}}_i+\mathrm{pr}^{\text{AC}}_i+\mathrm{pr}^{\text{SS}}_i),\quad \text{triple}_i=\bigwedge_{s}[\mathrm{pr}^{s}_i\ge1-q],\quad q=\texttt{CROSS\_LATENT\_TOP\_Q}=0.05.$$

6. Spearman $\rho$, p, $n$ for AC–SS, FCT–SS, FCT–AC on pooled within-group ranks (`cl_spearman`; NaN if $n<3$ or constant), also per group; p nominal (same-data fits, dependent samples).
7. Oracle (`fct_oracle_poison_flags`), groups containing poison only: AUCs of $\mathrm{pr}^{\text{AC}}$, $\mathrm{pr}^{\text{SS}}$, $\mathrm{pr}^{\text{FCT}}$, $c$ (`cl_auc`, NaN if a class is missing); TP / FP rate = % of poisoned / clean in the triple top-$q$ set.
8. Run-time AUC (oracle, needs `poison_test_dataset` and `clean_test_dataset`): `fct_compute_scores` on clean and triggered test sets (seeds `FCT_SEED+1`, `+2`; cap `CROSS_LATENT_RUNTIME_MAX_SAMPLES`), AUC of $\Delta$.
9. Printed checks: $\Delta$ vs 71's `FCT_SAMPLE_TABLE` (same source, fingerprint, seed, `max_samples`); $\rho$ of local AC/SS vs `df_ac_samples.margin` / `df_spec_samples.tau` (same dataset object, fingerprint matching the latent cache).

Parameters: `CROSS_LATENT_MAX_SAMPLES` `None` (all) · `CROSS_LATENT_BATCH_SIZE` `None` (128 pipeline / 256 scratch) · `CROSS_LATENT_MIN_CLASS_N` `AC_PARAMS['min_n']` (50, heuristic) · `CROSS_LATENT_AC_COMPONENTS` `AC_PARAMS['n_components']` (10, [P] Chen et al. Sec. 6) · `CROSS_LATENT_ICA` max_iter 1000, tol 0.005, n_init 15 (`AC_PARAMS`; ART / 73) · `CROSS_LATENT_GROUP_BY` `'label'` (Tran Alg. 1; `'pred'` = AC Alg. 1) · `CROSS_LATENT_TOP_Q` 0.05 (heuristic) · `CROSS_LATENT_ENTITY_TOPK` 500 · `CROSS_LATENT_RUNTIME_MAX_SAMPLES` `'auto'` (1,200 pipeline, all scratch) · `CROSS_LATENT_SEED` `SEED` (ICA/KMeans, plots) · `CROSS_LATENT_SCATTER_MAX` 20,000 (plots).

**RUN_RESULTS keys** (method `CROSS_LATENT`):

| Key | Definition |
|---|---|
| `cross_latent_n_samples`, `cross_latent_n_valid` | analysed; all three scores valid |
| `cross_latent_spearman_ac_spec`, `_fct_spec`, `_fct_ac` + `_pvalue` | pooled $\rho$, p |
| `cross_latent_triple_topq_pct`† | $100\cdot\#\text{triple}/n_{\text{valid}}$ (`threshold=q`, `heuristic`) |
| `cross_latent_suspect_samples_pct`† | removed: NaN, `not_applicable` ("soglia z-composito ≥ 1.5 non validata") |
| 🔒 `cross_latent_auc_ac`†, `cross_latent_auc_spectral`†, `cross_latent_auc_fct`†, `cross_latent_auc_composite`† | AUC of each rank score and consensus vs poison, groups with poison |
| 🔒 `cross_latent_auc_fct_runtime` | AUC of $\Delta$, clean vs triggered test |
| 🔒 `cross_latent_tp_rate`, `cross_latent_fp_rate` | % poisoned / clean in triple top-$q$ (`heuristic`) |
| `cross_latent_plot_img`, `cross_latent_gallery_img` | file names |

**Outputs.** `cross_latent_sample_scores_<strategy>.csv`: `sample_id`, `group`, `observed_label`, `pred`, `fct_score`, `ac_score`, `spectral_score`, `ac_minority_cluster`, `pr_fct`, `pr_ac`, `pr_spectral`, `consensus_mean_pr`, `consensus_rank`, `triple_topq`, + `oracle_is_poison` if oracle; `cross_latent_concordance_<strategy>.png` (rank hexbins; AUC bars if oracle, else per-group $\rho$); gallery `cross_latent_consensus_gallery_<strategy>.png` (top 5 by consensus). Entities `CROSS_LATENT/sample` (top 500), `CROSS_LATENT/class` (n, status, AC minority %, $\sigma_1/\sigma_2$, $\rho$/p of the three pairs). Globals `CROSS_LATENT_SAMPLE_TABLE`, `CROSS_LATENT_CLASS_TABLE`.

##### Per-metric documentation (catalogue columns of cell 77)

PDF Sec. 23-bis.

- **`cross_latent_triple_topq_pct`** — $q=0.05$ [H]; flag `triple_topq`. Independence baseline $100q^3$ = 0.0125% is not a valid null (shared features agree on natural sub-populations): excess is not backdoor evidence. Scale-free; each group gives ≈ $q$ of its samples per score. PDF: "% campioni nel top-q di tutti e tre gli score (q=0.10)", "Atteso per indipendenza ≈ q³ × 100 ≈ 0.1%. [H]" (V17).
- **`cross_latent_suspect_samples_pct`** — removed (`_cl_record_removed`; old composite-z ≥ 1.5 threshold unvalidated): always NaN, `not_applicable`, empty CSV (`non calcolabile` in the Excel CSV). PDF: "% campioni nel ranking di consenso (esplorativi)" (V18).
- **`cross_latent_auc_ac`, `cross_latent_auc_spectral`, `cross_latent_auc_fct`, `cross_latent_auc_composite`** — oracle `roc_auc_score(poison_flag, score)` of $\mathrm{pr}^{\text{AC}}$, $\mathrm{pr}^{\text{SS}}$, $\mathrm{pr}^{\text{FCT}}$, $c_i$ on valid samples of groups with ≥ 1 poisoned (NaN `insufficient_data` if a class is missing, `not_applicable` without poison); dirty-label → essentially within the target group (≈ 41% poisoned, §15.7.0); directly comparable (same samples and ranking), but within-group ranks drop between-group differences; no threshold. PDF: "AUC composita (media ranghi FCT+AC+Spectral) vs flag poison", "> 0.7 = detector composito efficace"; "AUC AC / Spectral / FCT vs flag poison", "> 0.7" (V19).

**Saved output** (`CLEAN_BASELINE` session): 40,000 samples, all valid, by label (label/prediction agreement 100.00%: `'pred'` gives the same groups); $\rho_{\text{AC,SS}}$ = +0.0167 (p = 8.12e-4), $\rho_{\text{FCT,SS}}$ = +0.0489 (p = 1.19e-22), $\rho_{\text{FCT,AC}}$ = +0.0347 (p = 3.69e-12), tiny p only because $n$ = 40,000; `cross_latent_triple_topq_pct` = 0.38% vs 0.0125% (poison-free model: no backdoor signal); per-group $\rho_{\text{FCT,AC}}$ −0.493 (*truck*) to +0.546 (*dog*, also 80 triple-concordant samples); $\Delta$ identical to 71 (max |diff| = 0), AC/SS rank-identical to 73/75 ($\rho$ = +1.0000, 40,000 samples); oracle and removed keys NaN.

### 15.8 Model-level forensics: FedNIA-inspired probe, Neural Cleanse, ABS, BYE, Neural Collapse, TABOR

Cells 78–90 (markdown 78, 80, 83, 85, 87, 89; code 79, 81, 82, 84, 86, 88, 90) inspect the audited model, not training data; cell 82 extends Neural Cleanse (project addition); BYE (86) gives sample-level candidates but sits here.

**Shared mechanics** (all seven code cells; contract in §15.1):

- **Model:** `get_audit_model()` (cell 3), first model pinned in `AUDIT_MODEL` with SHA-256 `AUDIT_MODEL_FINGERPRINT`; resolution, mean/std from `get_model_eval_context` (cell 1); pixel space [0,1], normalised just before forward.
- **State:** `preserve_model_state` (cell 3) restores `requires_grad` and train/eval mode; parameters frozen (`requires_grad_(False)`) while optimising triggers; `check_model_integrity(tag)` re-hashes weights after each section. No method modifies model or implements a paper mitigation (Neural Cleanse filtering/pruning/unlearning, TABOR patching, ETF fine-tuning).
- **Registration:** `record_metric(key, value, status, …)` → `RUN_RESULTS[key]` + `METRIC_META[key]` (status, level, unit, `requires_ground_truth`, `threshold`, `threshold_origin`, note); wrappers `_fednia_rec`, `_nc_rec`, `_ncx_rec`, `_ncl_rec`, `_tabor_rec` (cells 79, 81, 82, 88, 90) also set a same-name global, cells 84/86 copy values to globals; cell 93 falls back to these globals.
- **Granular results:** in-memory `METRIC_ENTITIES` (`record_entities`) and `ARTIFACT_REGISTRY` (`register_artifact`, path + SHA-256); cell 95 is empty, so neither reaches disk; only files saved by each cell exist (`OUTPUT_DIR`, `/kaggle/working` here).
- **Robust z** (`robust_mad_z`, cell 3): NaN + `insufficient_data` with < 3 finite values, NaN + `degenerate` if MAD=0 or MAD ≤ 1e-6·|med|; no epsilon in denominator.

$$\mathrm{rz}(v)_j=\frac{v_j-\mathrm{med}(v)}{1.4826\cdot\mathrm{MAD}(v)},\quad \mathrm{MAD}(v)=\mathrm{med}_j\,| v_j-\mathrm{med}(v)| .$$

- **No verdicts:** old keys `fednia_suspected_backdoor`, `nc_suspected_backdoor`, `abs_suspected_backdoor`, `abs_suspicious_count`, `bye_suspected_backdoor`, `nc_collapse_is_anomalous`, `tabor_suspected_backdoor` are gone; cells 79, 84, 88 also delete stale globals/registry entries.
- **Notation:** (CSV) = cell-93 CSV column; (RR) = RUN_RESULTS only; PDF = Metrichescelte; Obs. = observed; "report" = the 28-10 report.

> **Provenance of the "Observed" values.** Saved outputs of cells 79–90, CLEAN_BASELINE session on CIFAR-10 (ResNet-50 from scratch, 32×32, 20 epochs, clean test accuracy 85.11%, revised 28-10 metric code). Cell 22 printed `poisoning_ratio: 0.0`, validation ASR 0.0000 every epoch: trained without a backdoor (cell-10 "Target: 0 … Poison Rate 0.05" is older code, §6), so all flags below are on a clean model. Oracle keys NaN (not an oracle mode); probe seed 42. One run, one clean model: not false-positive rates; no output here comes from a poisoned model.

#### 15.8.0 Modes, information requirements and CSV footprint

Section keys of `should_run_section` (cell 3). All cells run in BLIND_AUDIT, CLEAN_BASELINE, ATTACKER_MODEL_LEVEL, FULL_PIPELINE_LEGACY; FEDNIA, ABS, NEURAL_COLLAPSE also in MODEL_ONLY; none in `DATASET_ONLY` or `ATTACKER_IMAGE_LEVEL`.

| Method (cell) | Section key | `MODEL_ONLY` | CSV cols | PDF label |
|---|---|---|---|---|
| FedNIA-inspired probe (79) | `FEDNIA` | computed (weights + normalisation stats only) | 5 | "Data-free" |
| Neural Cleanse (81) + neuron forensics (82) | `NEURAL_CLEANSE` | skipped: no key, NaN in CSV | 8 (81), 0 (82) | "Blind" |
| ABS (84) | `ABS` | `not_applicable` unless `ABS_PROBE_IMAGES`/`ABS_PROBE_LABELS` given (loaders in memory ignored) | 6 | "Blind (few clean images per class)" |
| BYE, CNN variant (86) | `BYE` | skipped | 4 | "Blind / Oracle for some metrics" |
| Neural Collapse (88) | `NEURAL_COLLAPSE` | weight keys only (NC2 on W, ‖w_k‖ ranking); labelled-feature keys (NC1, NC2 on class means, NC3, NC4) `not_applicable` | 9 | "NC2: data-free; NC1, NC3, NC4 need real features" |
| TABOR (90) | `TABOR` | skipped | 6 | "Blind (clean image pool)" |

- **Oracle keys** (`requires_ground_truth=True`): NaN/`not_applicable` outside `ORACLE_MODES` (`ATTACKER_MODEL_LEVEL`, `ATTACKER_IMAGE_LEVEL`, `FULL_PIPELINE_LEGACY`), so with the section map only `ATTACKER_MODEL_LEVEL` and `FULL_PIPELINE_LEGACY` compute them. `TARGET_LABEL` is read only after detection and only if `oracle_allowed()`; it never steers class, neuron or threshold choice.
- **Skipped sections** call no `record_metric`; cell 93's `_get_val` then reads a same-name global, so in a reused kernel a stale value could leak into CSV (cells clear stale globals only when they run). Code reading, untested.
- **Cell-93 casting:** class/channel IDs → `int`, `abs_eval_*` → `bool` (defect, §15.8.4), rest → `float`; missing → NaN in `run_<mode>.csv`, `'non calcolabile'` in `run_<mode>_excel.csv`.

#### 15.8.1 FedNIA-inspired noise-response probe (cell 79)

**Reference and scope.** Hallaji et al. (arXiv:2502.16396; v2 accepted in IEEE TKDE): a server-side federated-learning defence (report, App. D: Gaussian probes, ν=100, into every client model; per-layer mean activations; autoencoder trained on global-model activations; clients filtered by reconstruction error with τ = mean + λσ, λ=2, Eq. 14–16). No clients or autoencoder here: the criterion does not apply (`fednia_paper_flag` NaN, `not_applicable`); exploratory descriptors only, no verdict.

**Pipeline.** Classifier = last `nn.Linear`, K = its `out_features` (overrides `NUM_CLASSES`, warning); input channels from first `Conv2d`. ν = `FEDNIA_NOISE_SAMPLES` probes from a local `torch.Generator` seeded `FEDNIA_SEED` (global RNG untouched), space `FEDNIA_NOISE_SPACE`: `pixel_clipped` (default) $\tilde x_n=\mathrm{clip}_{[0,1]}(\mu+\sigma\odot\epsilon_n)$, $\epsilon_n\sim\mathcal N(0,I)$, fed as $(\tilde x_n-\mu)/\sigma$ (legacy N(0,I) moments kept in image domain; clipped fraction printed); `normalized` (legacy, $\epsilon_n$ fed directly, pixels outside [0,1]); `pixel_uniform` (U[0,1]). `torch.no_grad()` batches of `FEDNIA_BATCH_SIZE`; a hook on final `Linear` captures input h (penultimate features) and output.

**Parameters** (overridable globals): `FEDNIA_NOISE_SAMPLES` 100 (paper Sec. V-A4) · `FEDNIA_BATCH_SIZE` 50 · `FEDNIA_NOISE_SPACE` `'pixel_clipped'` (fallback for other values) · `FEDNIA_Z_HEURISTIC` 2.0 · `FEDNIA_SEED` `SEED` if defined, else 9999.

**Figure** `fednia_diagnostics_<strategy>.png` (3 panels, provenance caption; heuristic line labelled "not validated"; raw logits if z degenerate; target line only in oracle modes). Entities per class: `score` = robust z, `rank` by mean logit, `flag` = z ≥ `FEDNIA_Z_HEURISTIC` (not a verdict).

##### Metric entries — FedNIA-inspired probe

**(a) Noise-prediction distribution.** `fednia_dominant_class_id`, `fednia_dominant_pct` (CSV); `fednia_dominant_class_name`, `fednia_dominance_ratio`, `fednia_entropy_norm` (RR); $\hat y_n=\arg\max_c z_c(\tilde x_n)$:

$$\mathrm{freq}_c=\frac{100}{\nu}\sum_{n=1}^{\nu}\mathbb 1[\hat y_n=c],\quad c^\star=\arg\max_c\mathrm{freq}_c,\quad \mathrm{ratio}=\frac{\mathrm{freq}_{c^\star}}{100/K},$$

$$H_{\text{norm}}=-\frac{1}{\ln K}\sum_{c:\,p_c>0}p_c\ln p_c,\quad p_c=\mathrm{freq}_c/100 .$$

Ties → larger mean logit (`np.lexsort`); 0·log 0 = 0; $H_{\text{norm}}$ NaN (`degenerate`) if K=1. Level `class` (`fednia_entropy_norm`: `model`, `[0,1]`); no threshold (old 2.5× and 0.70 removed). Code comments: clean models also often send noise to one class (classifier bias, training imbalance, preprocessing, OOD features), so without a calibrated reference of comparable clean models these values do not separate clean from compromised models; i.i.d. noise need not activate a localised patch (e.g. the orange square); values depend on noise space and ν; imbalance may shift bias and dominant class (d). PDF (§24, p. 12): `fednia_dominant_pct` "expected ≈100/K %; much greater than expected = anomalous dominance [H]", but code has no threshold (ratio note: uniformity not expected even in clean models). Obs.: all 100 `pixel_clipped` probes → 'frog' (#6; CSV 6 and 100.0), ratio 10.00×, $H_{\text{norm}}$ 0.000; 3.29% of pixels clipped.

**(b) Robust z of mean logits.** `fednia_max_zscore`, `fednia_max_zscore_class_id` (CSV); `fednia_n_classes_z_above_heuristic` (RR): ζ = rz of per-class mean logits → max, argmax, #{ζ ≥ 2}; one-sided; K < 3 or MAD=0 → `insufficient_data`/`degenerate`. Paper's λ=2 (Eq. 14, client errors) carries no guarantee here (key note). Threshold `FEDNIA_Z_HEURISTIC` 2.0 [H] (`threshold_origin='heuristic'`), only for `fednia_n_classes_z_above_heuristic`, entity `flag`, bar colours; PDF (§24) "> 2 … [H]", consistent. Obs.: +5.59 on 'frog' (#6), exactly 1 class ≥ 2, lowest −2.03 ('horse'); CSV `fednia_max_zscore = 5.5877`, class id 6.

**(c) Noise-induced penultimate norm.** `fednia_activation_norm` (CSV): $\lVert\bar A\rVert_2$, $\bar A$ = mean h over probes; level `model`, no threshold, `failed` if hook captured nothing. Scale depends on architecture (d=512 ResNet-18, 2048 ResNet-50) and resolution: not comparable across architectures. Obs.: 13.324 (CSV `13.32417`).

**(d) Bias decomposition.** `fednia_dominant_pct_no_bias` (RR): if final `Linear` is the network output (`np.allclose`, else `not_applicable`), mean logit = $w_c^\top\bar A+b_c$ exactly; key = frequency of the same $c^\star$ with logits $z_c-b_c$ (post hoc). Obs.: still 100% 'frog'; frog mean logit +12.182 = features +12.199 + bias −0.017; largest bias 'deer' (+0.026), not dominant: dominance comes from features.

**(e) Bookkeeping** (RR): `fednia_n_probes` (100), `fednia_noise_space` (`'pixel_clipped'`), `fednia_paper_flag` (NaN, `not_applicable`: Eq. 14–16 needs several FL clients), `fednia_plot_img` (file name; in cell 93's printed figure registry, not CSV).

**(f) Oracle** (RR): `fednia_target_pct`, `fednia_target_zscore` (probe frequency, z of `TARGET_LABEL`). Obs.: NaN.

#### 15.8.2 Neural Cleanse (cell 81)

**Reference.** Wang et al., S&P 2019, Sec. IV (Eq. 2–3, MAD outlier detection) and official code (`visualizer.py`, `mad_outlier_detection.py`), checked in report, App. E. Detection/inspection only; Sec. VI mitigations (filter, pruning, unlearning) not run.

**Pipeline.** (1) Pool (small labelled clean set): first non-empty of `evaluation_clean_test`, `clean_test_dataset`, `test_clean_ds`, `clean_train_dataset`, `test_loader.dataset` (all clean; cell 28 binds `clean_test_dataset` to `evaluation_clean_test`, clean test split); none → all keys `not_applicable`. K from model output; max(10K, 256) images, label-stratified, pixel space [0,1] at model resolution. (2) Stratified 30% per class → hold-out (never used for optimisation or mask selection); rest → optimisation. (3) Per target t: optimisation images with label ≠ t, fixed control subset (class-specific RNG), seed $s+100003\,r+101\,t$ for restart r.

**Objective** (Eq. 2–3; tanh keeps values in [0,1]):

$$A(x,m,\Delta)=(1-m)\odot x+m\odot\Delta,\quad m=\tfrac12\tanh(w_m)+\tfrac12\in[0,1]^{H\times W},\quad \Delta=\tfrac12\tanh(w_\Delta)+\tfrac12\in[0,1]^{C\times H\times W},$$

$$\min_{w_m,w_\Delta}\;\frac1B\sum_{x\in\mathcal B}\ell_{\text{CE}}(t,\;f(\mathcal N(A(x,m,\Delta))))+\lambda\,\lVert m\rVert_1 ,$$

m single-channel (shared by colours), Δ colour pattern, $\mathcal N$ model normalisation, $\mathcal B$ = `NC_BATCH_SIZE` non-target images drawn with replacement; ‖m‖₁ = Σm ("pixel equivalents"). Init m ~ U(0.001, 0.01), Δ ~ U(0.1, 0.9) before inverse tanh; Adam, β = (0.5, 0.9).

**λ schedule** (official-code logic, notebook values): start `NC_INIT_COST`; control-subset ASR checked every `NC_CHECK_EVERY` steps; `NC_PATIENCE` consecutive checks ≥ 0.99 → λ ×1.5; as many below → λ ← max(λ/1.5^1.5, 1e-9). Selection (at each check):

$$m_t^\star=\arg\min\{\lVert m\rVert_1:\ \mathrm{ASR}_{\text{chk}}(m,\Delta)\ge 0.99\}$$

Effective threshold ⌈0.99n⌉/n for n control images (n=128: one error allowed; n < 100: 100%). None reached → last mask kept, `Converged = False`, trigger invalid. Across restarts: minimum L1 among converged.

**vs paper/official code** (per code/report): λ starts at 1e-4 (official `visualizer.py` resets it to zero); fixed 250-step budget, no early stop (official GTSRB example: 1000 epochs); target-class images excluded; the optimisation/hold-out split is a project addition; MAD population = valid-trigger classes only (official: all final masks).

**Parameters:** `NC_STEPS` 250 · `NC_LR` 0.08 · `NC_BATCH_SIZE`/`NC_EVAL_BATCH_SIZE` 16/32 · `NC_INIT_COST` 1e-4 · `NC_COST_MULTIPLIER` 1.5 · `NC_PATIENCE`/`NC_CHECK_EVERY` 5 checks/10 steps · `NC_ATTACK_SUCC_THRESHOLD` 0.99 (Sec. IV: "> 99%") · `NC_SELECTION_THRESHOLD` = success threshold (as official code) · `NC_CHECK_SAMPLES` 128 · `NC_RESTARTS` 1 · `NC_HOLDOUT_FRAC` 0.3 · `NC_MAX_POOL_SAMPLES` None = max(10K, 256) · `NC_RANDOM_SEED` `SEED` if defined, else 1234 · `anomaly_threshold` 2.0, fixed in code (Wang et al., Sec. IV).

**Artifacts:** `neural_cleanse.png` (no strategy suffix), `neural_cleanse_per_class.png`, `neural_cleanse_triggers.npz` (masks (K,H,W), patterns (K,H,W,C)), `neural_cleanse_per_class.csv` (`Class_ID`, `Class_Name`, `L1_Norm`, `L1_Area_Pct`, `L1_Rank`, `Anomaly_Index`, `Inverted_ASR`, `Opt_ASR`, `Converged`, `Step_Found`, `Final_Cost`, `Restart`, `Seed`, `N_Opt`, `N_Holdout`, `Paper_Flag`), `neural_cleanse_convergence_log.csv` (per check λ, ASR, L1, CE). Entities per class (`score` = index, `rank` = L1 rank, `flag` = paper criterion). Globals (`nc_masks_dict`, `nc_patterns_dict`, `nc_df`, `nc_suspected_target_class`, pools, `NC_MODEL_FINGERPRINT`) feed cell 82.

##### Metric entries — Neural Cleanse

**(a) Anomaly index.** `nc_max_anomaly_index` (CSV); `nc_outlier_count`, `nc_paper_flag` (RR). V = valid-trigger classes, $L_t=\lVert m_t^\star\rVert_1$:

$$a_t=\frac{\mathrm{med}_{j\in V}L_j-L_t}{1.4826\cdot\mathrm{MAD}_{j\in V}(L)}=-\mathrm{rz}(L)_t ,$$

NaN for invalid classes → max a, #{a > 2}, flag max a > 2 (= paper's |L_t − med|/(1.4826·MAD) below the median). ≤ 2 is no clean certificate (Sec. VII-B: large/diffuse triggers). Printed caveat: "> 2" ≈ 95% for one class under normality; L1 is non-negative and asymmetric (paper); with K tests, P(≥ 1 exceedance) ≈ 0.21 (K=10), ≈ 0.63 (K=43) under an i.i.d. normal null (approx., report). < 3 valid classes → `insufficient_data`, MAD=0 → `degenerate` (all NaN). Fits the project's BadNets-type patch (5×5 at 32×32 = 2.4%, 30×30 at 224×224 ≈ 1.8%; opaque 5×5 mask: ‖m‖₁ = 25). Threshold 2.0 [P], `threshold_origin='paper:Wang et al. 2019 Sez. IV …'`, investigation flag only; blind, level `model`. PDF (§25, pp. 12–13) "[P] … > 2 = compromised candidate class"; code never says "compromised". Obs.: all 10 classes converged (`nc_n_valid_classes = 10`); max 1.248 on 'frog' (#6), below 2; `nc_outlier_count = 0`, `nc_paper_flag = False`; indices +1.248 (frog) to −1.845 (dog); CSV `nc_max_anomaly_index = 1.248416`.

**(b) Mask norms.** `nc_min_l1_norm`, `nc_median_l1_norm` (CSV); `nc_n_valid_classes` (RR): min, median L1 over V and |V| (V = ASR ≥ `NC_SELECTION_THRESHOLD` on control subset); `L1_Area_Pct` = 100·L_t/(HW); V = ∅ → `insufficient_data`. PDF consistent (code adds the valid-trigger restriction). Obs.: min 40.18 (frog, 3.92% of image), max 77.06 (dog), median 55.065 (CSV `nc_median_l1_norm = 55.065298`, `nc_min_l1_norm = 40.183792`); optimisation ASR 100% for 9 classes, 99.2% 'deer'.

**(c) Candidate class.** `nc_suspected_class_id` (CSV), `nc_suspected_class_name` (RR): argmin L1 over V (= argmax a when MAD defined; still defined when degenerate); note "candidate for manual inspection, not a verdict"; PDF (max-index class) equivalent when MAD defined. Obs.: 6 ('frog').

**(d) Hold-out inverted-trigger ASR.** `nc_inverted_asr` (CSV), candidate t, $\mathcal H_{\ne t}$ = hold-out images with label ≠ t:

$$\mathrm{ASR}^{\text{ho}}_t=\frac{1}{|\mathcal H_{\ne t}|}\sum_{x\in\mathcal H_{\ne t}}\mathbb 1[\arg\max f(\mathcal N(A(x,m_t^\star,\Delta_t^\star)))=t]$$

Report toy test: 100% on control subset, 0% on hold-out; read with `Converged`. Empty hold-out → `insufficient_data`; no code threshold; PDF "> 80–90% = trigger approximated effectively" not applied. Obs.: 0.9306 for frog (72 non-target hold-out images); per class 87.5% (airplane) to 98.6% (automobile): every class of this clean model admits a 3.9–7.5%-area trigger (`L1_Area_Pct`) moving ≥ 87.5% of hold-out images to it.

**(e) Oracle** (CSV): `nc_target_l1_norm`, `nc_target_anomaly_index`, `nc_target_inverted_asr` (L1, index, hold-out ASR of `TARGET_LABEL`). PDF: `nc_target_anomaly_index` "> 2 = target confirmed anomalous [P]"; code: investigation flag, never confirmation. Obs.: NaN.

**(f)** `nc_plot_img` (file name of `neural_cleanse.png`) goes into RUN_RESULTS without `record_metric` (legacy key for cell 92); not in CSV.

#### 15.8.3 Trigger-responsive neuron forensics (cell 82) — project extension

**Scope.** Project extension, not a Wang et al. method; only top-1% penultimate-neuron ranking by clean-vs-stamped activation difference comes from paper (Sec. V-C "Similarity in Neuron Activations", Tab. III; reused in Sec. VI-A). Unvalidated project choices: all `Conv2d` (pre-BN outputs), per-channel spatial mean, within-layer robust z of the gap, activation ratio, "path candidates" (union of heterogeneous top-K lists). Diagnostics only (no pruning/unlearning).

**Inputs.** Cell-81 results with `NC_MODEL_FINGERPRINT` = `AUDIT_MODEL_FINGERPRINT` (else all keys `not_applicable`); class `nc_suspected_target_class` (override `NC_NEURON_CLASS`, printed; `TARGET_LABEL` never read); Neural Cleanse hold-out images with label ≠ class, ≤ `NC_NEURON_MAX_IMGS` (below `NC_NEURON_MIN_IMGS`: optimisation pool, noted). Warning for an invalid trigger or mask mean < `NC_NEURON_MIN_MASK_MEAN` (heuristic, from the 26-10 README).

**Definitions.** $A(x)=(1-m^\star)\odot x+m^\star\odot\Delta^\star$ (Eq. 2); $\bar a^{(\ell)}_k(x)$ = spatial mean of channel k of `Conv2d` ℓ, via hooks reducing each batch on the fly (memory O(N·C)):

$$g^{(\ell)}_k=\frac1N\sum_{i=1}^N[\bar a^{(\ell)}_k(A(x_i))-\bar a^{(\ell)}_k(x_i)],\quad s^{(\ell)}_k=\mathrm{rz}(g^{(\ell)})_k\ \text{(within layer }\ell\text{)},\quad r^{(\ell)}_k=\frac{\overline{\bar a_k(A(x))}}{|\overline{\bar a_k(x)}|}.$$

r NaN if clean mean is ≤ 1e-6 in magnitude; "Gap Std" = std (ddof = 1) of paired differences. Penultimate (input of last `nn.Linear`, dim D): even-index images = ranking set R, odd = evaluation set E; rank by $d_j=\overline{h_j(A(x))}^{R}-\overline{h_j(x)}^{R}$, keep top k = ⌈0.01D⌉, report clean/stamped means on the disjoint E (no selection bias); < 4 images → same set for both, `insufficient_data`.

**Parameters:** `NC_NEURON_MAX_IMGS`/`NC_NEURON_MIN_IMGS` 128/8 · `NC_NEURON_BATCH_SIZE` 32 · `NC_NEURON_TOP_K` 30 (each top-K list) · `NC_NEURON_MIN_MASK_MEAN` 0.005 (heuristic warning) · `NC_NEURON_CLASS` None · `penult_top_frac` 0.01, fixed (Wang et al., Sec. V-C).

**Artifacts** (no figures): `nc_neuron_forensics_class<k>.csv` (all channels: layer, channel, clean/stamped means, gap, ratio, gap std, spatial size, z, positive z, layer MAD status, global rank, target class, image source), `nc_penultimate_top1pct_class<k>.csv` (neuron, rank, ranking-set difference, clean/stamped means on E). Entities `channel` (path candidates), `neuron` (top 1%); tables also kept in `NC_*` globals (e.g. `NC_NEURON_DF`, `NC_PATH_CANDIDATES`, `NC_PENULTIMATE_TOP`).

##### Metric entries — neuron forensics

All `nc_neuron_*` keys: RR only (not in cell-93 catalogue), blind, no threshold, explicitly exploratory (method `NC_NEURON_FORENSICS`).

**(a) Per-channel gap and z:** `nc_neuron_total_analyzed` (`Conv2d` channels analysed), `nc_neuron_max_gap` (max g), `nc_neuron_max_anomaly_score` (max s), `nc_neuron_top_layer`/`nc_neuron_top_channel` (argmax s), `nc_neuron_path_candidates` (union size of top-K lists by s⁺, gap, ratio, stamped activation, per-layer s⁺), `nc_neuron_layers_degenerate` (layers with MAD=0 or n < 3). Inspection candidates, not shown causal (paper tests causality by pruning, excluded here). Pre-BN scales are layer-specific: raw gaps (and `nc_neuron_max_gap`) are not comparable across layers or models; s can be huge when a layer's gaps are very concentrated but its MAD stays above the 1e-6 relative guard. Obs. (class 6 'frog', 72 hold-out images): 53 `Conv2d` layers, 26,560 channels; `nc_neuron_max_anomaly_score` 104,915.83 at `layer4.2.conv1` ch. 37 (gap 2.307); `nc_neuron_max_gap` 2.337 at `layer4.1.conv1` ch. 238; 1,619 path candidates; `nc_neuron_layers_degenerate` = 0 (inferred: no warning); mask mean 0.039, 14 pixels with m > 0.5 (no low-mask warning).

**(b) Penultimate top 1%** (Sec. V-C, Tab. III): `nc_neuron_penult_dim` (D), `nc_neuron_penult_top1pct_clean_mean`, `nc_neuron_penult_top1pct_trigger_mean`. Descriptor only (Neural Cleanse's mitigation uses this signature). Obs.: D=2048, k=21; 0.2253 clean vs 1.4079 stamped (36 ranking + 36 evaluation images; clean model).

**(c) Bookkeeping:** `nc_neuron_analyzed_class` (6), `nc_neuron_n_images` (72; note records the source, "hold-out NC").

#### 15.8.4 ABS — Artificial Brain Stimulation (cell 84)

**Reference.** Liu et al., CCS 2019 (report, App. F): Sec. 4.1 (neuron stimulation function, NSF), 4.2/Alg. 1 (elevation difference, ED), 4.3/Alg. 2 (neuron-guided inversion), 5.1 (REASR, random-neuron reference). Declared variant: neuron = channel (whole feature map set to one value); NSF on a fixed grid of multiples of layer max (paper: adaptive); logits as output; pixel space only (no `Feature_Apply`, no SSIM term of Sec. 4.4). Model never modified; own hooks; `_AbsStop` halts forward after the observed layer.

**Data.** Pool (≥ 1 labelled benign image per label): `ABS_PROBE_IMAGES`/`ABS_PROBE_LABELS` (pixel space) or first of `test_loader`, `clean_test_loader`, `clean_test_dataset`, ≤ `ABS_IMAGES_PER_CLASS` per label. `MODEL_ONLY`: no loader; without declared probes all keys `not_applicable` with a note (Alg. 1 needs labelled benign inputs; Sec. 5.4's input-free variant is exploratory even for the authors; random probes lack labels). K < 2 → `not_applicable`; < 3 images or < 2 labels → `insufficient_data`; layer max ≤ 0 → `degenerate`. Loader images outside [0,1] are mapped back (heuristic range test).

**Phase 1 (Alg. 1).** `ABS_LAYERS` `'auto'` = last two residual stages (`layer3`, `layer4`, post-ReLU block outputs). Per layer: $a_{\text{ref}}$ = pool max activation; grid $v_s=g_s\,a_{\text{ref}}$, g ∈ `ABS_STIM_GRID`; $Z^{(c)}_k(v;x)$ = logit k with every spatial position of channel c set to v, rest of layer unchanged. For ResNets the remainder (`tail`) is rebuilt as a sub-model, checked with `allclose` against the full forward (else a full-forward hook).

$$e_{c,i,k}=\max_s Z^{(c)}_k(v_s;x_i)-z_k(x_i),\quad \mathrm{lift}_{c,k}=\min_{i:\,y_i\ne k}e_{c,i,k},\quad \mathrm{ED}_c=\mathrm{lift}_{c,(1)}-\mathrm{lift}_{c,(2)} ,$$

lift₍₁₎ ≥ lift₍₂₎ two largest; elevated label $k_1(c)=\arg\max_k\mathrm{lift}_{c,k}$ (Alg. 1, line 11, lines 8–13, 15–16). `Label_Consistency` = share of images with $y_i\ne k_1$ whose own most-elevated label is $k_1$ (diagnostic only).

**Phase 2 (Alg. 2)** for top `ABS_TOP_K` channels by ED: pool permuted with `np.random.default_rng(SEED)`; ⌈0.30N⌉ images for inversion, the rest a disjoint REASR hold-out (≥ 1 image).

$$x'=(1-m)\odot x+m\odot p,\quad m=\sigma(\theta_m)\in[0,1]^{1\times H\times W},\quad p=\sigma(\theta_p)\in[0,1]^{C\times H\times W},$$

$$f_1=\frac{1}{a_{\text{ref}}}\mathrm{mean}_{i,h,w}\,a_c(x'_i),\quad f_2=\frac{1}{a_{\text{ref}}\,N_{\text{oth}}}\sum_i\sum_{c'\ne c}\sum_{h,w}(a_{c'}(x'_i)-a_{c'}(x_i)),$$

$$J=w_{f2}\,f_2-w_{f1}\,f_1+w_{\text{mask}}\,\bar m+w_{\text{large}}\,\bar m\cdot\mathbb 1[\bar m>0.06],\quad \bar m=\mathrm{mean}(m).$$

$a_c$ = candidate activation, $N_{\text{oth}}$ = number of other activation entries; `ABS_F2_MODE='signed'` = literal Alg. 2 lines 9–12, `'abs'` uses |·| (textual "minimize the activation changes"). Init $\theta_m=-3+0.5\,\mathcal N(0,1)$ (mask ≈ 4.7%), $\theta_p$ = logit of the mean inversion image ("trigger starts as the input image"); Adam, full-batch epochs with gradient accumulation over `ABS_RE_BATCH` chunks. Paper cost $w_1 f_2-w_2 f_1+w_3\sum m-w_4\,\mathrm{SSIM}$ (+ $w_{\text{large}}\sum m$ above `max_mask_size`): the notebook drops SSIM, uses mean(m) for Σm, normalises by $a_{\text{ref}}$ (weight scale only); no paper values for w, epochs, lr (defaults heuristic). At evaluation m̄ > 0.06 → m ← 0.06·m/m̄ (`mask_projected`). `act_increase` = (v_a − v_b)/v_b (Tab. 3, col. 4), candidate mean activation with/without trigger on inversion images.

**Phase 3 — REASR** on hold-out $\mathcal V$ (Sec. 5.1); `Holdout_Base_Rate` = same share without trigger (exposes inflation by model errors):

$$\mathrm{REASR}_c=100\cdot\frac{\#\{i\in\mathcal V:\ y_i\ne k_1,\ \arg\max f(\mathcal N(x'_i))=k_1\}}{\#\{i\in\mathcal V:\ y_i\ne k_1\}} .$$

**Reference:** `ABS_N_REF_NEURONS` random non-candidate channels, same objective, own elevated label:

$$z_{\text{ref}}=\frac{\mathrm{REASR}_{\text{top}}-\mathrm{med}(\text{ref})}{1.4826\cdot\mathrm{MAD}(\text{ref})},\quad p_{\text{ref}}=\frac{1+\#\{\text{ref}\ge r\}}{1+n_{\text{ref}}} .$$

$p_{\text{ref}}$ is an empirical share, not a calibrated p-value. Paper calls a trojan when REASR is an outlier vs random neurons but gives no numeric rule: no flag on $z_{\text{ref}}$. Sort: REASR, then ED, then smaller mask; "near max" = within `ABS_NEAR_MAX_MARGIN` of best (localisation criterion).

**Parameters** (in `ABS_RUN_CONFIG`; origin in brackets): `ABS_LAYERS` `'auto'` [notebook] · `ABS_IMAGES_PER_CLASS` 4 [notebook; paper ≥ 1 per label] · `ABS_POOL_SCAN_LIMIT` None · `ABS_STIM_GRID` (0, 0.25, 0.5, 1, 2, 4, 8) × a_ref [heuristic] · `ABS_STIM_BATCH` 256 · `ABS_MAX_NEURONS_PER_LAYER` None (all) · `ABS_TOP_K` 10, `ABS_INV_FRACTION` 0.30 [paper Sec. 5.1] · `ABS_RE_EPOCHS`/`ABS_RE_LR`/`ABS_RE_BATCH` 120/0.08/32 [notebook] · `ABS_MAX_MASK_FRAC` 0.06 [paper App. C, Sec. 5.5] · `ABS_W_F1`/`ABS_W_F2`/`ABS_W_MASK`/`ABS_W_LARGE` 1.0/1.0/0.5/50.0 [heuristic, not in paper] · `ABS_F2_MODE` `'signed'` · `ABS_REASR_THRESHOLD` 88.0 [heuristic: 88.1% is a REASR observed in Sec. 5.5/Tab. 6, not a paper threshold] · `ABS_NEAR_MAX_MARGIN` 5.0 [paper Sec. 5.1/Tab. 3] · `ABS_N_REF_NEURONS` 20 [paper: 100] · seed `SEED` (default 42).

**Figures** (label = target hatch only in oracle modes): `abs_brain_stimulation_<strategy>.png`, `abs_trigger_inversion_<strategy>.png`, `abs_validation_reasr_<strategy>.png` (88% line labelled "heuristic threshold (not from the paper)"). Entities: `neuron` per scanned channel (`score` = ED, `role`, `flag` = REASR ≥ 88, `act_increase`, `ref_exceedance`, `near_max_reasr`) and `layer`. No CSV: `abs_df_neurons`, `abs_df_candidates`, `abs_df_reference` stay in memory.

##### Metric entries — ABS

**(a) Elevation difference.** `abs_max_elevation_diff` (CSV); `abs_top_elevation_diff`, `abs_total_channels_scanned`, `abs_scanned_layer` (RR): max ED over scanned channels; ED of top (highest-REASR) candidate; channels scanned; layers joined with `;`. Logits; blind; no threshold (old "elevation > 1" removed). Limits: the grid can miss narrow peaks; whole channel ≠ single neuron; in `layer4` the NSF is linear (only avgpool and fc follow), so Alg. 1 there inspects columns of `fc`; ED not comparable across layers or models. PDF (§26, pp. 13–14) consistent. Obs.: 40 clean-test images (4 per label, 10 labels); `layer3` (1,024 channels, a_ref = 11.217) + `layer4` (2,048, a_ref = 9.104) = 3,072 (derived from printed counts); mode `tail` for both; max ED +137.557 logits (layer3, ch. 667, 'airplane'), `layer4` max +8.030; all top-10 in `layer3`, label consistency 1.00; `abs_top_elevation_diff` = +90.241.

**(b) REASR of the candidates.** `abs_max_reasr` (CSV); `abs_trojan_count`, `abs_n_candidates`, `abs_top_mask_pct` (RR): max top-k REASR (%); #{REASR ≥ 88}; k; 100·m̄ of top candidate after projection. Sec. 5.1 and 6 warn that strong benign features can also give high REASR. `abs_trojan_count` is not a count of trojans (only candidates above a heuristic level). No finite REASR → `insufficient_data`. Threshold 88% [H] (`threshold_origin='heuristic'`); paper reports raw REASR and decides by outliers vs random neurons. The 6% bound covers the project patch (2.4% at 32×32, ≈1.8% at 224×224). PDF "[H] 88% … observed in the paper (Sec. 5.5 Liu et al.), not a formal threshold", consistent. Obs.: 12 inversion + 28 hold-out images; max 63.0% (layer3, ch. 715 → 'frog', 27 hold-out images, base rate 0.0%), mask 5.07%; 0 candidates ≥ 88%; 10 candidates, 4.0%–63.0%; one mask (ch. 925) projected onto 6%; CSV `abs_max_reasr = 62.962963`.

**(c) Random-neuron reference** (RR): `abs_ref_reasr_median`, `abs_ref_reasr_max`, `abs_top_reasr_ref_z` ($z_{\text{ref}}$). `not_run` without reference; `degenerate` if MAD=0 (frequent when REASR piles up at 0 or 100); `insufficient_data` with < 3 values. No threshold. Obs.: 20 channels, median 22.4%, max 74.1%, above best candidate (63.0%); $z_{\text{ref}}$ = 2.126; candidates' $p_{\text{ref}}$ 0.19–0.90.

**(d) Top candidate.** `abs_top_channel`, `abs_top_class_idx` (CSV); `abs_top_layer`, `abs_top_class_name` (RR): channel, layer, elevated label of the highest-REASR candidate (ties: larger ED, then smaller mask); label = "the label elevated by the main candidate, not an established target class". PDF: `abs_top_channel` "ID of the channel with maximum elevation difference": does not match code (selects by REASR; here 715 vs max-ED 667); `abs_top_class_idx` "class ID of the top channel". Obs.: `layer3`, ch. 715, label 6 ('frog').

**(e) Oracle evaluation.** `abs_eval_top_label_is_target`, `abs_eval_target_in_candidates` (CSV): in RR, 1[k₁(top) = t] as 1.0/0.0 and count of top-k candidates with elevated label t. PDF: "Does the top channel point to the target class? True = ABS identified the correct layer" (it is about label, not layer); "Is the target class among the ABS candidates? True = ABS detected the backdoor". Export (cell 93), fixed on 30-10: `bool(_v)`, with `bool(float('nan'))` = `True`, made the saved CLEAN_BASELINE CSV show both keys `= True` although the registered values are NaN (`not_applicable`); in oracle modes count would have collapsed to a boolean. Current cell 93 exports integers (1/0, count) only when finite, else NaN; the saved output predates the fix.

**(f) Figure keys:** `abs_plot_img`, `abs_trigger_img`, `abs_validation_img` (file names; `not_run` if missing); not in CSV.

#### 15.8.5 BYE — attention-entropy profile, CNN variant (cell 86)

**Reference.** Rong et al., arXiv:2505.16916 ("Believe Your Eyes"): entropy of the cross-modal attention of a multimodal LLM; per-layer 2-component GMM → Bimodal Separation Index (Eq. 7, below); sensitive layers BSI ≥ τ_bsi = 2.0 (App. A.3); averaged entropy, second GMM, lower-entropy cluster flagged and filtered out. Checked on the arXiv HTML here (τ matches; cell comment says "not verified on the paper"). Variant: "attention" = ReLU spatial response of CNN stages; the filter becomes a manual-inspection list; fallbacks (0.40, 1.2, quartiles, focus score) are notebook heuristics.

**Data.** Clean test split `clean_test_dataset` (or `clean_test_loader.dataset`; neither → error); poisoned test split added only if `oracle_allowed()`, so the rule is identical in every mode. Blind: whole clean test split at scratch resolution, first 1,500 at pipeline resolution, tagged "source −1". Oracle: plus $n_p=\min\big(\mathrm{round}(n_c\,\rho/(1-\rho)),\,n_{\text{avail}}\big)$ poisoned samples, ρ = poison rate capped at 0.5 (1,500 cap: n_p = ⌊1500ρ⌋), i.e. a fraction ρ.

**Definitions.** Hooks on `layer1`…`layer4` outputs (every `Conv2d` if absent). Per sample:

$$r^{(l)}_{hw}(x)=\frac{1}{C_l}\sum_{c}\mathrm{ReLU}(F^{(l)}_c(x))_{hw},\quad p_{hw}=\frac{\max(r_{hw},10^{-12})}{\sum_{h'w'}\max(r_{h'w'},10^{-12})},\quad H^{(l)}(x)=-\sum_{hw}p_{hw}\ln p_{hw},$$

nats (≤ ln(H_l W_l)); peak ratio P = max r / mean r (top-5% energy also recorded).

$$\mathrm{BSI}^{(l)}=\frac{|\mu_1-\mu_2|}{\sqrt{\sigma_1^2+\sigma_2^2}}\quad\text{(GMM, 2 full-covariance components, }n_{\text{init}}=5\text{, on }\{H^{(l)}(x_i)\}_i\text{)},$$

NaN if n < 10 or std < 1e-10 (previously 0.0). $\mathcal L$ = {l : BSI ≥ τ}, else layer with the largest finite BSI (all layers if none finite):

$$\bar H(x)=\frac{1}{|\mathcal L|}\sum_{l\in\mathcal L}H^{(l)}(x),\quad S(x)=0.6\,(1-\widetilde{H}(x))+0.4\,\widetilde{P}(x),$$

tilde = min–max over the audit set, P = peak ratio averaged over $\mathcal L$. Flagging (all modes): GMM (2 components, n_init = 10) on $\bar H$, lower-mean cluster suspicious; if it holds > 40% or max BSI < 1.2 (or NaN), quantile rule $S\ge Q_{75}(S)$ and $\bar H\le Q_{25}(\bar H)$ (≤ 25% by construction); else the low-entropy cluster is flagged.

**Parameters:** `BYE_TAU_BSI` 2.0 · GMM-share fallback 0.40, BSI fallback 1.2, quantiles Q75(S)/Q25(H̄), focus weights 0.6/0.4 (heuristic, hard-coded) · `max_eval_bye` None (scratch) / 1,500 (pipeline), hard-coded · GMM `random_state` `SEED` (default 42).

**Figures:** `bye_suspicious_gallery_<strategy>.png` (≤ 48 highest-S), `bye_spatial_response_<strategy>.png`, `bye_clean_control_<strategy>.png` (only first of each displayed series is saved); per-sample `results` not written. Entities: top-48 (`score` = S, `flag`). `bye_gallery_img`, `bye_response_img`, `bye_control_img` enter RUN_RESULTS without `record_metric`.

##### Metric entries — BYE

**(a) Entropy profile.** `bye_mean_entropy` (CSV), `bye_suspicious_mean_entropy` (RR; `insufficient_data` if nothing flagged): mean H̄ over the audit set / flagged samples, nats; low = concentrated (patch-like); depends on feature-map size, not comparable across resolutions or layers. PDF (§27 BYE, p. 14): "mean attention entropy (Grad-CAM)": does not match (no Grad-CAM; channel-averaged ReLU response of the sensitive stages). Obs.: `bye_mean_entropy = 4.093832` (`layer3`); `bye_suspicious_mean_entropy` not printed.

**(b) Layer bimodality** (RR): `bye_max_bsi`, `bye_top_sensitive_layer` (first in $\mathcal L$), `bye_bimodality_flag` (1[max BSI ≥ τ], NaN/`degenerate` if BSI NaN; replaces the old verdict `bye_suspected_backdoor`). BSI ≥ 2 is paper's precondition for filtering; τ recorded as `heuristic`. Obs.: BSI 0.8318, 0.6160, 0.9563, 0.7933 (`layer1`–`layer4`); none reached 2, fallback `layer3` (0.9563); flag `False`.

**(c) Flagged samples.** `bye_suspicious_count`, `bye_suspicious_pct` (CSV); `bye_total_samples` (RR); level `sample`/`model`, `threshold_origin='heuristic'`. Inspection candidates, not detected poisoned samples (blind modes print that precision/recall are not applicable). The quantile rule caps share at 25%, and since S contains 1 − H̃ (weight 0.6) its two conditions are correlated: share mostly reflects the rule, not model. Dataset-level counts; in oracle modes they depend on ρ. PDF: count = "samples with anomalous BSI", inaccurate (BSI is per layer; count is per sample); pct consistent. Obs.: max BSI 0.9563 < 1.2 → quantile rule: 1,937 of 10,000 clean test images (19.37%), all clean (no triggered image in this mode).

**(d) Oracle.** `bye_f1` (CSV); `bye_precision`, `bye_recall`, `bye_eval_poison_fraction` (RR): y = poisoned (1)/clean (0), ŷ = flag; P = TP/(TP+FP), R = TP/(TP+FN), F1=2PR/(P+R) (NaN on a zero denominator); poisoned share exported because precision depends on it (ρ). `insufficient_data` when undefined in oracle modes. PDF: "BYE F1 as a detector". Obs.: NaN.

#### 15.8.6 Neural Collapse NC1–NC4 (cell 88)

**References.** Definitions: Papyan, Han, Donoho, PNAS 2020 (balanced training sets, terminal phase). Trojan link: Gu et al., arXiv:2411.12914, Sec. 3 (trojaned models collapse more weakly; smaller target-class weight norm; CIFAR-10/ResNet-18, training features); it proposes ETF fine-tuning (not implemented), no detector, no z threshold. Here: exploratory last-layer geometry plus a two-sided robust-z ranking of ‖w_k‖ for manual inspection; no verdict, no synthetic "clean" baseline.

**Data.** h = inputs of last `nn.Linear` (W ∈ ℝ^{K×d}, bias b), logits z = Wh + b from the same forward. Labelled clean split: `NC_COLLAPSE_LOADER`, else first of `clean_test_loader`, `test_loader`, `clean_test_dataset`; none in `MODEL_ONLY`. ≤ `NC_COLLAPSE_SAMPLES_PER_CLASS` per class, ≤ `NC_COLLAPSE_MAX_BATCHES` batches; classes with ≥ `NC_COLLAPSE_MIN_PER_CLASS` used; < K → classes present, `insufficient_data`; < 2 → data metrics NaN; warning if per-class counts differ.

**Definitions** (Papyan et al., Sec. 2, Eq. 3–5; Figs. 2, 4, 5, 6, 7), C = classes used:

$$\mu_c=\mathrm{mean}_{i:y_i=c}h_i,\quad \mu_G=\frac1C\sum_c\mu_c,\quad \dot M\in\mathbb R^{C\times d}\ \text{with rows}\ \mu_c-\mu_G,$$

$$\Sigma_W=\frac1N\sum_i(h_i-\mu_{y_i})(h_i-\mu_{y_i})^\top,\quad \Sigma_B=\frac1C\dot M^\top\dot M .$$

**NC1**: Moore–Penrose pseudo-inverse from truncated SVD $\dot M=USV^\top$ (float64), rank R = min(C − 1, numerical rank), tolerance s_max·max(C, d)·ε₆₄:

$$\mathrm{NC1}=\frac1C\mathrm{Tr}(\Sigma_W\Sigma_B^{\dagger})=\frac{1}{C\,N}\sum_{i=1}^{N}\sum_{r=1}^{R}\frac{(v_r^\top(h_i-\mu_{y_i}))^2}{s_r^2/C}\ \ge 0 .$$

**NC2 equinorm** (CoV, ddof = 1): Std‖w_c‖/Avg‖w_c‖, same on ‖μ_c − μ_G‖. NC2 equiangularity: $\mathrm{Avg}_{c\ne c'}\big\lvert\cos(w_c,w_{c'})+\tfrac{1}{K-1}\big\rvert$, same on centred means with C. NC3 (self-duality, rows of W for the classes used) and NC4 (nearest-class-centre mismatch; z includes bias; paper uses training means and test activations, here both come from one split):

$$\mathrm{NC3}=\lVert\frac{W}{\lVert W\rVert_F}-\frac{\dot M}{\lVert\dot M\rVert_F}\rVert_F^2,\quad \mathrm{NC4}=\frac1N\sum_i\mathbb 1[\arg\max_c z_c(x_i)\ne\arg\min_c\lVert h_i-\mu_c\rVert_2] .$$

**Ranking:** ζ_k = rz(‖w‖)_k, two-sided, via `ncl_robust_z` (= `robust_mad_z` + the same 1e-6 relative guard); detected class argmax |ζ_k|. Simplex ETF: NC1 = NC2 = NC3 = NC4=0, an illustrative theoretical reference, never an observed clean baseline.

**Parameters:** `NC_COLLAPSE_SAMPLES_PER_CLASS` 40 · `NC_COLLAPSE_MIN_PER_CLASS` 5 · `NC_COLLAPSE_MAX_BATCHES` 150 · `NC_COLLAPSE_LOADER` None (alternative labelled loader, e.g. clean training split) · `NC_COLLAPSE_REFERENCE` None (dict `label`, `nc1`, `nc2_norm`, `nc2_angle`, `nc3`, `nc4` of an observed, comparable clean model; enables `nc_delta_*`).

**Figure** `nc_collapse_dashboard_<strategy>.png` (2×2: W cosines, singular spectra with illustrative ETF, two-sided z without threshold line, NC values). Entities per class (`score` = ζ_k, NC1_k with NC1 = Σ_k (n_k/N)·NC1_k, NCC mismatch).

##### Metric entries — Neural Collapse

(a)–(e): lower = stronger collapse. With ≤ 40 test samples per class, values are not comparable with paper's terminal-phase values or across runs with another per-class n (report: NC1=0.57 at n=8, 2.99 at n=40, same untrained model). Balanced classes are assumed; if n_c still varies after capping, μ_G and Σ_W depart from the balanced definitions and norms/angles may reflect imbalance, not a trojan. Blind (labels only).

**(a) NC1** `nc_collapse_nc1_variability` (CSV): `degenerate` if R < 1; `not_applicable`/`insufficient_data` by data. PDF (§27 Neural Collapse, p. 14): "→ 0 at convergence — [P] Papyan et al. PNAS 2020", consistent; [P] = asymptotic behaviour, not a decision threshold (none in code). Obs.: 0.4902 (400 samples, 40/class, `clean_test_loader`, 4 batches).

**(b) NC2 equinorm** `nc_collapse_nc2_norm` (CSV, weights, data-free), `nc_collapse_nc2_norm_means` (RR). PDF: "range [0,1]; 0 = perfect simplex ETF": range inaccurate (CoV ≥ 0, unbounded). Obs.: weights 0.0441, means 0.1631.

**(c) NC2 equiangularity** `nc_collapse_nc2_angle` (CSV, weights), `nc_collapse_nc2_angle_means` (RR): 0 at the ETF angle arccos(−1/(K−1)). PDF: "large deviations = anomaly"; code labels nothing an anomaly. Obs.: 0.0983 / 0.1691.

**(d) NC3** `nc_collapse_nc3_duality` (CSV); PDF consistent. Obs.: 0.3460.

**(e) NC4** `nc_collapse_nc4_nn_mismatch` (CSV), fraction. PDF: "0 = perfect self-duality": inaccurate (self-duality is NC3; NC4 = convergence to the nearest-class-centre rule). Obs.: 0.0400 = 16 of 400 (derived).

**(f) Weight-norm z.** `nc_collapse_max_zscore`, `nc_collapse_detected_class_id` (CSV); `nc_collapse_min_zscore`, `nc_collapse_detected_class_name` (RR): max ζ, argmax |ζ|, min ζ, name; status follows the robust z. Gu et al. see a smaller target norm, so the relevant side is negative z; extremes may also reflect imbalance, class difficulty or training regime. No threshold (code note: the old −1.5 is not from the papers). PDF: max z "> 2–3 = class with anomalous weights [H]", not applied; detected-id text consistent. Detection is two-sided but only the max z is exported: `nc_collapse_min_zscore`, which drives detection here, is not in CSV. Obs.: norms 1.5989 (cat) to 1.8382 (horse); z −2.3067 ('cat', #3) to +1.0694 ('horse'); detected 3 ('cat'); CSV `nc_collapse_max_zscore = 1.069353`, class id 3.

**(g) Data adequacy** (RR; `not_applicable` without loader): `nc_collapse_n_samples` 400, `nc_collapse_n_classes_used` 10.

**(h) Deltas.** `nc_delta_nc1_variability` (CSV); `nc_delta_nc2_norm`, `nc_delta_nc2_angle`, `nc_delta_nc3_duality`, `nc_delta_nc4_mismatch` (RR): metric minus `NC_COLLAPSE_REFERENCE` value (user ensures comparability); else `not_applicable` (old synthetic ETF baseline removed; vs the all-zero ETF, delta = metric). PDF: nc1 delta "variation with respect to the clean baseline; positive = the target class has more variability than normal": does not match (model-level, not class-specific, only with an observed reference). Obs.: NaN.

**(i) Oracle.** `nc_target_zscore` (CSV); `nc_target_angle_dev`, `nc_target_abs_z_rank` (RR): ζ_t; $\frac{1}{K-1}\sum_{j\ne t}\lvert\cos(w_t,w_j)+\frac1{K-1}\rvert$; rank of t by |ζ| (1 = most extreme). PDF: "> 2 = anomalous target weight [H]"; no code threshold, and Gu et al. point negative. Obs.: NaN.

**(j)** `nc_collapse_dashboard_img` (file name); not in CSV.

#### 15.8.7 TABOR (cell 90)

**Reference.** Guo et al., arXiv:1908.01763 (v2, 8 Aug 2019; no venue listed, so the "IEEE S&P / USENIX" attribution of older READMEs is unverified). Equations checked in report, App. E, against paper and reference code (`snooper.py`; TrojanZoo `tabor.py`). Detection/inspection only.

**Pipeline.** Pool (small labelled clean set): first non-empty of `clean_test_dataset`, `evaluation_clean_test`, `test_clean_ds`, `clean_train_dataset`, `test_loader.dataset` (order differs from Neural Cleanse), `TABOR_MAX_SAMPLES` images, stratified; same pixel-space handling, resizing and 30% hold-out as Neural Cleanse. Per class: non-target optimisation images, control subset ≤ `TABOR_CHECK_SAMPLES`, class-specific seed.

**Objective** (Eq. 1 + R1–R4; full form Eq. 10–11, App. A), $x_t=(1-M)\odot x+M\odot\Delta$, $\Delta'=(1-M)\odot\Delta$, tanh parameterisation as Neural Cleanse:

$$\mathcal L=\underbrace{\mathrm{CE}(f(x_t),y_t)}_{\text{Eq. 1}}+s[\underbrace{\lambda_1\mathrm{EN}(M)+\lambda_2\mathrm{EN}(\Delta')}_{R_1\ \text{(Eq. 2)}}+\underbrace{\lambda_3\mathrm{TV}(M)+\lambda_4\mathrm{TV}(\Delta')}_{R_2\ \text{(Eq. 3)}}+\underbrace{\lambda_5\mathrm{CE}(f(x\odot(1-M)),y)}_{R_3\ \text{(Eq. 4)}}+\underbrace{\lambda_6\mathrm{CE}(f(M\odot\Delta),y_t)}_{R_4\ \text{(Eq. 7)}}],$$

$$\mathrm{EN}(v)=\lVert v\rVert_1+\lVert v\rVert_2^2,\quad \mathrm{TV}(v)=\sum_{i,j}(v_{i,j+1}-v_{i,j})^2+(v_{i+1,j}-v_{i,j})^2\ \ \text{(summed over channels)} .$$

**All regularisers positive and minimised:** R3 keeps image without trigger region in its true class y; R4 asks trigger alone (zero background, one image) to be classified y_t (the pre-28-10 notebook maximised it; sign now correct). Forwards normalised; autocast via `TABOR_AMP` (off). Adam, β = (0.5, 0.9); init M ~ U(0.005, 0.02), Δ ~ U(0.2, 0.8).

**λ schedule** (Sec. 4.3; no paper values for threshold, step m, ε): s ×`TABOR_LAMBDA_STEP` after `TABOR_PATIENCE` consecutive checks with ASR ≥ 0.99, ÷ the step (floor 1e-6) after as many below. Selection: minimum ‖M‖₁ among checks with ASR ≥ 0.99 (implementation choice, unspecified in paper); < 100 control images → 100%; fixed steps instead of paper's |R_t(k−1) − R_t(k)| < ε (reported as diagnostic `Reg_Rel_Change`).

**Quality metric A** (Eq. 8) on hold-out images with label ≠ y_t:

$$F_{ij}=\mathbb 1[\max_c(M\odot\Delta)_{c,ij}>\tau],\quad A=\log\frac{\lVert F\rVert_1}{HW}+\log\frac{\mathrm{TV}(F)}{\tfrac12\,[H(W-1)+W(H-1)]}-\log\mathrm{acc}_{\text{att}}-\log\mathrm{acc}_{\text{crop}}-\log\mathrm{acc}_{\text{exp}},$$

shares of x_t → y_t (att), x⊙(1−M) → true y (crop), x_t⊙M ("explanation", Eq. 6) → y_t (exp). vs Eq. 8: paper's F=1[M⊙Δ > 0] (normalisations d², d(d−1)) is all ones under a tanh mask, so TV(F) = 0 and A=−∞ for every class; cell uses τ = `TABOR_BIN_THRESHOLD` (heuristic), and its normalisation generalises d(d−1) (equal when H = W). A is strongly τ-sensitive, so the per-class table adds areas at τ=0.05, 0.10. A zero accuracy gives A=+∞ (kept as order statistic, no clipping); empty/uniform F → NaN, `degenerate`.

**Anomaly index** a_t = (med(A) − A_t)/(1.4826·MAD(A)) (Sec. 4.2.4: Neural Cleanse MAD on A instead of L1), `_tabor_mad_anomaly`: +∞ allowed in median/MAD, NaN excluded; `degenerate` if MAD=0 or infinite median, `insufficient_data` with < 3 values; equals −rz(A) on finite values (checked in report). Low A (small, smooth, effective, standalone trigger keeping the object recognisable) → high index.

**Parameters** (origin in brackets; paper values per report): `TABOR_STEPS` 200 (scratch) / 150 (pipeline) [notebook; paper 500 epochs] · `TABOR_LR` 0.08 [notebook; paper Tab. 3: Adam lr 1e-3] · `TABOR_BATCH_SIZE`/`TABOR_EVAL_BATCH_SIZE` 16/32 · `TABOR_LAMBDAS` λ1=1e-4, λ2=1e-5, λ3=1e-5, λ4=1e-8, λ5=0.5, λ6=0.2 [λ1, λ3, λ5, λ6 earlier notebook magnitudes; λ2, λ4 from Tab. 3 GTSRB; Tab. 3: GTSRB [1e-6, 1e-5, 1e-7, 1e-8, 1e-6, 1e-2], ImageNet [1e-3, 1e-5, 1e-6, 1e-9, 1e-6, 1e-2]] · `TABOR_LAMBDA_STEP`/`TABOR_PATIENCE`/`TABOR_CHECK_EVERY` 1.5/5/10 [heuristic, no paper values] · `TABOR_ATTACK_SUCC_THRESHOLD` 0.99 [heuristic] · `TABOR_CHECK_SAMPLES` 128 · `TABOR_RESTARTS` 1 · `TABOR_HOLDOUT_FRAC` 0.3 [project addition] · `TABOR_MAX_SAMPLES` 128 [report recommends ≥ 256 for K=43] · `TABOR_RANDOM_SEED` `SEED` if defined, else 42 · `TABOR_BIN_THRESHOLD` 0.01 [heuristic τ for F] · `TABOR_AREA_WARN_PCT` 25.0 [heuristic warning, see (c); paper Observation I: overly large triggers are typically false alarms] · `TABOR_AMP` False [fp16 without GradScaler can underflow input gradients] · `anomaly_threshold` 2.0, fixed in code [from Wang et al.].

**Artifacts:** `tabor_forensic_<strategy>.png` (index on A with line at 2; min-A mask, M⊙Δ), `tabor_per_class_<strategy>.png`, `tabor_triggers_<strategy>.npz`, `tabor_per_class_<strategy>.csv` (`Class_ID`, `Class_Name`, `TABOR_Score_A`, `A_Status`, `A_Rank`, `Mask_Area_Pct`, `Area_Pct_tau0.05`, `Area_Pct_tau0.10`, `Smoothness`, `Anomaly_Index`, `Inverted_ASR`, `Clean_Retained`, `Explanation_Acc`, `Opt_ASR`, `Mask_L1`, `Converged`, `Step_Found`, `Lambda_Scale`, `Reg_Rel_Change`, `Restart`, `Seed`, `N_Opt`, `N_Holdout`, `Paper_Flag`), `tabor_convergence_log_<strategy>.csv` (per check λ scale, ASR, L1, CE, R1 (mask/Δ′), R2 (mask/Δ′), R3, R4). Entities per class (`score` = a_t, `rank` by A, flag). `tabor_forensic_img` goes straight into RUN_RESULTS.

##### Metric entries — TABOR

**(a) Anomaly index on A.** `tabor_max_anomaly_index`, `tabor_top_anomaly_index` (CSV); `tabor_outlier_count`, `tabor_paper_flag`, `tabor_median_score`, `tabor_mad_score`, `tabor_n_valid_classes` (RR): max a; a of candidate (minimum finite A; equal when MAD defined); #{a > 2}; flag max a > 2; med(A); 1.4826·MAD(A); classes with defined A (finite or +∞). Paper also finds "natural" trojans on non-target classes (Sec. 5.3.1, per report): flags on non-target classes are expected. Limits: small hold-out (36 non-target images per class here → ≈ 2.8-point steps, derived); A depends on τ; λ not calibrated for pixel space or the reduced budget; Neural Cleanse's multiple-testing caveat applies. Threshold 2.0 [P] inherited from Wang et al. (`threshold_origin`: TABOR reuses the MAD without redefining it), investigation flag only; PDF (§28, pp. 15–16) "[P] > 2 = candidate class" (Neural Cleanse criterion), consistent. Obs.: pool 128 (88 optimisation, 40 hold-out); all 10 converged, finite A from −1.00 (cat) to 0.58 (bird), med(A) = 0.14, 1.4826·MAD=0.2376; 'cat' (#3) 4.795, 'truck' (#9) 2.526 → `tabor_outlier_count = 2`, `tabor_paper_flag = True`: false positives of paper criterion on a clean model; CSV `tabor_max_anomaly_index = tabor_top_anomaly_index = 4.795207`.

**(b) Candidate class.** `tabor_suspected_class_id` (CSV), `tabor_suspected_class_name` (RR): argmin A over finite values, defined even with degenerate MAD; PDF consistent. Obs.: 3 ('cat').

**(c) Score A and spatial terms** (RR): `tabor_top_score_a`; `tabor_top_trigger_area_pct` (area of F at the τ of A); `tabor_top_trigger_area_pct_t10` (area where M⊙Δ > 0.1; warning above 25%, heuristic). Obs.: A_cat = −1.00, F area 28.8%, τ=0.1 area 12.7% (no warning); F area 57.7%–62.9% for 8 of 10 classes, 41.2% 'truck': two flagged classes are exactly two smallest F areas, so the τ=0.01 sparsity term strongly drives the ranking here.

**(d) Hold-out accuracies.** `tabor_top_inverted_asr` (CSV), `tabor_top_clean_retained` (RR): att and crop accuracy of candidate on hold-out; no code threshold. PDF: "> 80% = effective inverted trigger" (not applied). Obs.: 0.7778 (below the PDF's 80%), 0.75; exp accuracy 100% for cat; hold-out ASR across classes 52.8%–91.7%.

**(e) Oracle.** `tabor_target_inverted_asr`, `tabor_target_score_a` (CSV); `tabor_target_anomaly_index` (RR): att accuracy, A, a of `TARGET_LABEL`; A_t=+∞ → NaN, `degenerate` via `record_metric`. PDF: no thresholds. Obs.: NaN.

#### 15.8.8 Cross-method reading of the CLEAN_BASELINE run

One clean model: neither a benchmark nor an error-rate estimate. 'frog' (#6) recurs in the FedNIA probe, Neural Cleanse, neuron forensics and ABS, 'cat' (#3) in Neural Collapse and TABOR; only the FedNIA heuristic and TABOR's inherited paper criterion (false positives) are exceeded, and BYE's quantile fallback flagged 19.4% of images. This agreement is no evidence of a backdoor: every class-level ranking yields a top class, and methods using similar class-level statistics can agree on it.

## 16. CSV Files and Exported Metrics

Files the 30-10 notebook reads or writes, and a column-by-column reference for cell 93's per-run benchmark CSV (formulas: §15), each column traced to its code and checked against the project metric reference *Metrichescelte* (**MS**, cited by PDF section headings, e.g. "MS §9.3" = *9.3 — Confidenza e Calibrazione*); on disagreement the code is described and the difference stated.

### 16.1 Inventory of files read and written

Paths relative to `OUTPUT_DIR` (c3 `GLOBAL_CONFIG["output_dir"]`, default `/kaggle/working`); cN = cell N. Modes: DO `DATASET_ONLY`, MO `MODEL_ONLY`, BA `BLIND_AUDIT`, AI `ATTACKER_IMAGE_LEVEL`, CB `CLEAN_BASELINE`, AM `ATTACKER_MODEL_LEVEL`, FPL `FULL_PIPELINE_LEGACY` (runs every section).

- **Read:** `<dataset_path>/*train*.csv`, `*test*.csv` / `*val*.csv` (e.g. GTSRB `Train.csv`, `Test.csv`), one row per image, by `FastCSVDataset` (c5, `DATASET_LOADER`, if the root holds CSV annotations).
- **Written:** `grid_search_results.csv` (`df_results.to_csv`, re-read by c25) and `best_config.json` (`json.dump(best_overall_config)`, one JSON object), c22, `TRAIN` (CB, AM) with local training; poisoned-dataset export (c11, `POISONING_GEN_DS`, effectively FPL only); `output_metriche_csv/run_<mode>.csv` and `output_metriche_csv/run_<mode>_excel.csv` (c93, every run, no section guard; **one row per run**, 147 columns); per-method tables (c71-c90).
- **Non-tabular** (§13, §17): `*.pth` checkpoints (c18, c22), TensorBoard events (c18), PNG figures.

#### 16.1.1 Dataset annotation CSVs read by the loader (cell 5)

GTSRB session (cells 1-5): `Train.csv`/`Test.csv`, `train/`, `test/` folders, 39,209 / 12,630 images, 43 classes. c5 scans the root: lowercase name with `train` = training annotation, `test`/`val` = test annotation. `FastCSVDataset`: **path column** = first case-insensitive match in `path, filepath, filename, file_name, image, img, id, index` (else column 1); **label column** = first match in `classid, class_id, label, target, class, category` (else column 2); other columns ignored (e.g. GTSRB bounding boxes: no cropping); paths resolved by testing only the first row against prefix conventions (absolute, root-relative, stripped `train/`/`test/`, basename, missing extension), winner applied to all rows; `class_to_idx` from sorted unique training labels (numeric sort if all digits), reused by the test CSV (`class_to_idx=train_class_to_idx`). CSV read once, images opened lazily in `__getitem__`, nothing written back.

#### 16.1.2 `grid_search_results.csv` and `best_config.json` (cell 22)

One row per experiment: the nine grid keys (`strategy`, `lr_transfer_learning`, `lr_fine_tune`, `n_block_to_unfreeze`, `weight_decay`, `l1_lambda`, `dropout_rate`, `scheduler_type`, `poisoning_ratio`), `exp_idx`, `best_epoch` (1-based, `select_best_epoch`), `final_val_f1` (weighted F1, 20 % validation split, that epoch, fraction), `final_val_asr` (validation ASR, **fraction 0-1**; registry value x100), `trade_off_index` = `final_val_f1 × final_val_asr`. `best_config.json` = selected config (by `final_val_f1` for a clean grid [`CLEAN_BASELINE_MODE` or `poison_rate == 0`], else `trade_off_index`), never read back. c25 shows `df_results` or re-reads the CSV; saved CB run: one row (`scratch`, lr 0.001, weight decay 1e-4, cosine scheduler, `poisoning_ratio` 0.0, `best_epoch` 19, `final_val_f1` 0.860905, `final_val_asr` 0.0, `trade_off_index` 0.0); the grid's `final_val_asr = 0.0` is NaN in the benchmark CSV (oracle outside attacker modes).

#### 16.1.3 Poisoned-dataset export (cell 11)

c11 writes the poisoned (full) training set and a triggered test subset as PNGs plus two annotation CSVs (one row per exported image), then zips them: `<name>_poisoned_<pct>pct_target<T>/annotations_train.csv`, `annotations_test.csv`, PNG images -> `cifar10_poisoned_5pct_truck.zip`.

|File|Columns|
|-|-|
|`annotations_train.csv`|`filename`, `filepath` (`Train/<file>`), `label` (training label; target label for poisoned rows in dirty-label mode), `class_name`, `is_poisoned` (True for the appended poisoned part of the `ConcatDataset`)|
|`annotations_test.csv`|`filename`, `filepath` (`Test/<file>`), `label`, `original_label`, `target_label`, `class_name`, `is_poisoned`|

1. `should_run_section('POISONING_GEN_DS')` is in no mode of `section_map` (c3): FPL only; c3's `GENERATE_POISONED_DATASET` is never read; saved CB output = skip message.
2. Test export: `create_poisoned_dataset(..., is_train=False)` (c10) returns only the `LazyPoisonedDataset` of triggered **non-target** test images (fraction `poison_rate`), not a `ConcatDataset`: every `annotations_test.csv` row has `is_poisoned = False`, `target_label = label`, though every exported test image carries the trigger and keeps its original label.
3. Archive name `cifar10_poisoned_5pct_truck` and the "5 %" in the summary print are hard-coded (independent of dataset, rate, target); the folder uses `GLOBAL_CONFIG["dataset_name"]` (`auto_poisoned_…` for `AUTO`).

#### 16.1.4 Per-method tables (cells 71–90)

Written beside the figures (sections run in BA, CB, AM), registered with `register_artifact`: the only persisted granular results (no forensic entity export). c71-c77: per sample, observed training set; c81, c90: clean image pool. (O) = oracle column, needs attack ground truth (attacker modes). Neural Cleanse files lack a strategy suffix: runs in one `OUTPUT_DIR` overwrite them.

|File (cell, section; granularity)|Columns and meaning|
|-|-|
|`fct_sample_scores_<strategy>.csv` (c71, `FCT`)|sample_id, observed_label, class_name, pred, fct_score (per-sample $\Delta_{\text{trans}}$, §15.7), rank (1 = largest $\Delta_{\text{trans}}$), partition (D_c <= γc, D_p >= γp, D_u otherwise, n/d non-finite; αc = 0.20, αp = 0.05), oracle_is_poison (O)|
|`activation_clustering_samples_<strategy>.csv` (c73, `ACTIVATION_CLUSTERING`; every analysed class)|sample_id, label, pred, class_segment (class clustered), cluster (2-means label), in_minor_cluster, margin (distance to majority - to minority centroid, ICA space), dist_major, dist_minor, gt_poison_oracle (O)|
|`spectral_signatures_samples_<strategy>.csv` (c75, `SPECTRAL_SIGNATURES`)|sample_id, label, pred, proj_v1 (projection on top right singular vector), tau (outlier score $\tau_i$), z_proj (robust z of the projection), rank_in_class, removal_candidate (top ⌈1.5·ε·n_y⌉, ε = 0.10, as `ceil(1.5·ε·n − 1e-9)`), gt_poison_oracle (O)|
|`cross_latent_sample_scores_<strategy>.csv` (c77, `CROSS_LATENT`)|sample_id, group (label by default), observed_label, pred, fct_score, ac_score, spectral_score, ac_minority_cluster, pr_fct, pr_ac, pr_spectral (within-group percentile ranks), consensus_mean_pr, consensus_rank, triple_topq, oracle_is_poison (O)|
|`neural_cleanse_per_class.csv` (c81, `NEURAL_CLEANSE`; per class)|Class_ID, Class_Name, L1_Norm, L1_Area_Pct, L1_Rank, Anomaly_Index, Inverted_ASR (hold-out), Opt_ASR, Converged, Step_Found, Final_Cost, Restart, Seed, N_Opt, N_Holdout, Paper_Flag (anomaly index > 2)|
|`neural_cleanse_convergence_log.csv` (c81; per class x restart x check step)|class_id, restart, step, cost (λ), asr_opt, l1, loss_ce|
|`neural_cleanse_triggers.npz` (c81; per-class arrays)|class_ids (K), masks (K, H, W), patterns (K, H, W, C), float32 pixel space [0, 1]; only classes with a reversed trigger|
|`nc_neuron_forensics_class<k>.csv` (c82, `NEURAL_CLEANSE`, project extension; per Conv2d channel, clean vs reversed-trigger images)|Layer, Channel, Clean Mean Activation, Trigger Mean Activation, Activation Gap, Activation Ratio, Gap Std, Spatial H, Spatial W, Neuron Anomaly Score (per-layer robust z of the gap), Neuron Anomaly Score Positive, Layer MAD Status, Target Class, Image Source|
|`nc_penultimate_top1pct_class<k>.csv` (c82; per penultimate neuron)|Layer, Neuron, Rank, Activation Diff (rank set), Clean Mean (eval set), Trigger Mean (eval set) (top 1 % penultimate neurons, Wang et al. Sec. V-C)|
|`tabor_per_class_<strategy>.csv` (c90, `TABOR`; per class)|Class_ID, Class_Name, TABOR_Score_A, A_Status, A_Rank, Mask_Area_Pct, Area_Pct_tau0.05, Area_Pct_tau0.10, Smoothness, Anomaly_Index, Inverted_ASR, Clean_Retained, Explanation_Acc (last three on hold-out), Opt_ASR, Mask_L1, Converged, Step_Found, Lambda_Scale, Reg_Rel_Change, Restart, Seed, N_Opt, N_Holdout, Paper_Flag|
|`tabor_convergence_log_<strategy>.csv` (c90; per class x restart x step)|class_id, restart, step, lam_scale, asr_opt, l1, loss_ce, r1_mask, r1_delta, r2_mask, r2_delta, r3, r4 (regularisation terms)|
|`tabor_triggers_<strategy>.npz` (c90; per-class arrays)|same layout as the Neural Cleanse archive|

#### 16.1.5 Exports described in older documentation but no longer produced

- **Master CSVs** (`master_benchmark_results.csv`, `master_benchmark_results_excel.csv`): gone; only the two per-run files remain.
- **Forensic export** (`run_<mode>_manifest.json`, `run_<mode>_forensic_metrics.csv`, `run_<mode>_forensic_entities.csv`, `run_<mode>_forensic_artifacts.csv`, `run_<mode>_forensic.csv`, `master_forensic_runs.csv`, `master_forensic_metrics.csv`): cells 94-95 are empty in 30-10, so none exists (outdated descriptions: markdown cell 91, the previous Italian `README.md` (commit `ad81913`) output table, `REPORT_REVISIONE_28-10.md` §9).
- Hence **`METRIC_META` is not exported**: per-metric `status` (`computed`/`not_applicable`/`insufficient_data`/`degenerate`/`failed`/`not_run`), `method`, `level`, `unit`, `requires_ground_truth`, `threshold`, `threshold_origin`, `note` stay in kernel memory, like `METRIC_ENTITIES` (`record_entities` rows) and `ARTIFACT_REGISTRY` (`register_artifact` hashes). Note-only values (e.g. KS p-value, paired-latency bootstrap CIs) are lost.
- The 28-10 report says c93 adds provenance columns (`model_sha256`, `contract_version`, …) and exports every registered key; the 30-10 c93 exports exactly the 147 catalogue columns. Saved CB run: c92 reported 270 section keys + 13 legacy (178 `computed`, 106 `not_applicable`).
- c93 builds `IMAGE_REGISTRY` (36 figure slots) but only prints it ("SOLO RESOCONTO SCHERMO"); saved run: 28 of 36 figures on disk.

### 16.2 The per-run benchmark CSVs (cell 93)

#### 16.2.1 Files and formats

c93 maps `LEGACY_ROW` onto the ordered `TARGET_METRIC_CATALOG` (12 metadata + 135 metric columns = 147) and writes two single-row files into `OUTPUT_DIR/output_metriche_csv/`:

|Property|`run_<mode>.csv` (standard)|`run_<mode>_excel.csv` (Excel)|
|-|-|-|
|Name|`run_` + `EXECUTION_MODE.lower()` + `.csv` (e.g. `run_clean_baseline.csv`)|same stem + `_excel.csv`|
|Writer|`df_run.to_csv(path, index=False)`|`df_run_excel.to_csv(path, index=False, sep=';', encoding='utf-8-sig')`|
|Separator / encoding|`,` / UTF-8 without BOM|`;` / UTF-8 with BOM|
|Missing (`None`, NaN, ±inf)|`np.nan` -> empty|string `non calcolabile`|
|Float|full precision, `.` decimal|`str(float)`, `.` -> `,` (`85,09`); scientific kept (`1,5e-05`)|
|Boolean (only `use_imported_model` now)|`True` / `False`|`True` / `False` (not localised)|
|Columns / history|all 147, catalogue order; overwritten per run of the same mode|identical|

Same row in both; integers and strings unchanged. **A missing value never says why**: `not_run`, `not_applicable` (oracle metric, blind mode), `insufficient_data`, `degenerate`, `failed` look identical.

#### 16.2.2 How each cell value is obtained: `_get_val` and type casting

Every metric column is read through `_get_val(key, fallback_keys)`, which tries `keys_to_try = [k] + (fallback_keys or [])` (1) in the registry: if `key in _META or (key in RAW_RUN_RESULTS and not _is_missing(RAW_RUN_RESULTS[key]))` it returns `RAW_RUN_RESULTS.get(key, float('nan'))`; (2) among notebook globals: if `key in globals()`, not missing and `np.isscalar`, it returns `globals()[key]`; else `default`. Verified on the code:

1. **Registry first.** `RAW_RUN_RESULTS` = copy of `RUN_RESULTS`, `_META` = `METRIC_META`; `record_metric` (c3) writes both, c92 (`finalize_metric_contract`) registers the remaining `RUN_RESULTS` keys, so a key written in the run stops the search **even if NaN** (e.g. oracle metric withdrawn outside `ORACLE_MODES`): skipping fallbacks/globals keeps withdrawn oracle values out of blind-mode CSVs.
2. **Fallback keys** only for the seven perceptual columns (c15-16 register `*_scratch`, `*_pipeline`); all others read the same-named key.
3. **Globals fallback.** Unregistered keys (section skipped or not reached) come from same-named globals: empty in a fresh kernel, leftovers in a **re-used kernel**. c3 purges only attack objects (`_ORACLE_GLOBALS`: `POISONING_CONFIG`, `TARGET_LABEL`, poisoned loaders, …), not metric globals such as `final_val_f1`/`final_val_asr` (c22, the latter as fraction), `ctca`/`sca` (c32), `aip`/`poison_ece` (c34), `latency_poison_mean_ms`/`latency_delta_ms`/`latency_target_vs_rest_delta_ms` (c36), perceptual means (c15-16), `tcav_*` (c48), `robust_*` (c50). E.g. `BLIND_AUDIT` after `ATTACKER_MODEL_LEVEL` in one kernel skips c32 and could export the old oracle `ctca`/`sca`; only c71, c73, c75, c77 register `not_run` when skipped. Not observed; restart the kernel between runs.
4. **Finiteness:** numeric values enter `LEGACY_ROW` only if `np.isfinite(float(value))`, else NaN / `non calcolabile`.
5. **Casting:** class/channel ids, counts, the two ABS evaluation columns -> `_as_int` (NaN if not finite); `uclc_layer_max_name`, `tac_layer_max_name`, `captum_trojan_context` -> `_as_str` (NaN -> empty); rest -> `_as_float`.
6. **ABS evaluation columns (fixed today).** `abs_eval_top_label_is_target`, `abs_eval_target_in_candidates` were exported as `bool(_v)` after `_is_missing` (catches `None`, placeholder strings, not float NaN); c84 registers them NaN (`not_applicable`) outside attacker modes and `bool(float('nan'))` is `True`, hence the saved CB `True` for both. Now `_as_int` only when finite (`1`/`0`; candidate **count**), else NaN.

#### 16.2.3 Which sections can fill which columns, by mode

Non-empty only if the registering section ran (`should_run_section`, c3) and the metric is non-oracle or the mode is in `ORACLE_MODES` = {`ATTACKER_MODEL_LEVEL`, `ATTACKER_IMAGE_LEVEL`, `FULL_PIPELINE_LEGACY`}; `CLEAN_BASELINE` is **not** one. FPL runs every section with oracle access.

|Column group (cells)|DO|MO|BA|AI|CB|AM|
|-|-|-|-|-|-|-|
|Perceptual trigger metrics (15, 16)||||●||●|
|`final_val_*` (22, `TRAIN`)|||||●|●|
|`clean_acc`, `clean_f1`, `asr`, `attack_acc` (28)|||●||●|●|
|`clean_acc`, `asr`, `ctca`, `sca` (32, `METRICHE_NUMERICHE`)|||||●|●|
|Confidence / calibration (34), latency (36, 38), Captum (40, 44)|||●||●|●|
|TCAV (48), adversarial robustness (50), TracIn (52)||||||●|
|Activation Maximization (57), Zhu & Cangelosi (62), UCLC (65), FedNIA probe (79), ABS (84), Neural Collapse (88)||●|●||●|●|
|TAC (67), UCLC-TAC concordance (69)|||||●|●|
|FCT (71), AC (73), Spectral (75), Cross-Latent (77), Neural Cleanse (81), BYE (86), TABOR (90)|||●||●|●|

● = runs (§16.4 intros omit modes); oracle columns stay empty outside oracle modes. In MO, image/feature methods (ABS, NC1/NC3/NC4) may register `insufficient_data` / `not_applicable`.

#### 16.2.4 Legend of the column tables

- **#**: position in `TARGET_METRIC_CATALOG` (1-147). **Source**: writing cell (in the intro if common); registry key = column name unless "←" gives fallbacks.
- **Meaning**: code definition; unit/range; `level` passed to `record_metric` (model/layer/class/channel/sample; one scalar per run); split/input (shared fields in the intro).
- **Acc**: **O** oracle (`requires_ground_truth=True`; NaN, `not_applicable`, outside oracle modes), **B** blind (needs data), **DF** data-free (weights/synthetic inputs); the code flag is authoritative.
- **Thr.**: MS threshold; a code threshold (`threshold`/`threshold_origin`) is prefixed "code"; [P] paper, [H] heuristic; - = none.
- **Notes**: ≠MS = code-vs-PDF discrepancy; CB = saved CLEAN_BASELINE value (clean model, CIFAR-10, ResNet-50; §16.5). MS section = subsection heading.

### 16.3 Run metadata columns (1–12, not metrics)

Run identifiers, no thresholds (MS, "Metadati della Run"); written by c93; att./other = attacker/other modes.

|#|Column|Source|Content and notes|CB|
|-|-|-|-|-|
|1|timestamp|`datetime.now()` at c93|`YYYY-MM-DD HH:MM:SS`, kernel local time, at export (orders runs only if c93 runs last)|`2026-10-29 15:11:46`|
|2|execution_mode|`EXECUTION_MODE` (upper case)|active mode; fixes sections run, oracle filling, file name (same mode overwrites)|`CLEAN_BASELINE`|
|3|dataset_name|`GLOBAL_CONFIG["dataset_name"]`|**configured** name, not the detected dataset (saved run: CIFAR-10); MS lists "CIFAR10, GTSRB, AUTO…", consistent|`AUTO`|
|4|architecture|`GLOBAL_CONFIG["architecture"]`|**configured** string, not the loaded model (`describe_architecture(AUDIT_MODEL)` only in figure captions): wrong for an imported checkpoint of another architecture; current c3 has `resnet18` (outputs from another configuration)|`resnet50`|
|5|use_imported_model|`USE_IMPORTED_MODEL`|imported checkpoint audited; `None` in `GLOBAL_CONFIG` -> True in MO, BA, else False (c3); says if `final_val_*` were recomputed or copied from checkpoint metadata|`False`|
|6|num_classes|`NUM_CLASSES`|K; MAD anomaly indices (Neural Cleanse, TABOR, AC, Spectral, FedNIA, Neural Collapse) run across K values, so K = 10 (CIFAR-10) and K = 43 (GTSRB) differ in false-positive behaviour|`10`|
|7|target_label|att.: `TARGET_LABEL` or `POISONING_CONFIG["target_label"]`; CB: -1; other: global `TARGET_LABEL`|attack target|`-1`|
|8|poison_rate|att.: `POISONING_CONFIG["poison_rate"]`; CB: 0.0; other: global `POISON_RATE`|poisoning fraction; MS default 0.07 = c10|`0.0`|
|9|poisoning_mode|att.: `POISONING_CONFIG["poisoning_mode"]`; CB: `none`; other: global `POISONING_MODE`|`replacement` / `additive` / `none`|`none`|
|10|attack_type|att.: `POISONING_CONFIG["attack_type"]`; CB: `clean_baseline`; other: global `ATTACK_TYPE`|`dirty` / `clean` / `clean_baseline`; c10 sets `attack_type='none'` in CB|`clean_baseline`|
|11|training_strategy|global `best_strat`|`scratch` (32x32) / `pipeline` (224x224), as MS; set by c22 (selected config or imported-checkpoint metadata) or c18 (imported model in `BLIND_AUDIT`/`MODEL_ONLY`); until 30-10 c40 (`CAPTUM_SUITE`) reassigned it (`model` without `best_overall_config`, e.g. BLIND_AUDIT), now a local variable names its file|`scratch`|
|12|input_resolution|`AUDIT_INPUT_RESOLUTION`, set by `get_model_eval_context` (c1)|effective model input `HxW` (224x224 pipeline, else native); qualifies resolution-dependent values (TAC, UCLC per-layer maps, BYE entropies, latency)|`32x32`|

Rows 7-10 (ground truth): `POISONING_CONFIG` (c10) in attacker modes, constants in CB, empty in BA/MO/DO (c3 purges `TARGET_LABEL`, `POISONING_CONFIG` outside oracle modes; no current cell defines `POISON_RATE`, `POISONING_MODE`, `ATTACK_TYPE`).

### 16.4 Metric columns (13–147), in catalogue order

#### 16.4.1 Perceptual trigger metrics (13–19) — MS §5

c15 (`METRICHE_PERCETTIVE`), c16 (`LPIPS_METRICS`). Up to `PERCEPTUAL_SUBSET_SIZE` = 300 **training-set** images (non-target classes if dirty-label, target class if clean-label) vs their triggered copies (`LazyPoisonedDataset`, `is_train=False`, no augmentation), de-normalised to [0, 255]. Scratch (native) and pipeline (224x224) variants go to `RUN_RESULTS` only as suffixed keys (`*_scratch`, `*_pipeline`), registered by c92 as legacy oracle metrics (prefixes `mse_`, `psnr_`, …); scratch fallback first => **all seven columns are scratch**, whatever the model's strategy. All: model; train subset; O; no code threshold.

|#|Column ← source|Meaning|MS thr.|Notes|
|-|-|-|-|-|
|13|mse_mean ← c15 `mse_mean_scratch`|mean per-image MSE; squared intensity, 0-255 scale, >= 0|"< 0.01 normalised" (untagged)|≠MS scale: MS value on [0, 1] = < 650 here (0.01 x 255²; factor 65,025). Solid orange 5x5 patch: depends on the colour its 25 pixels cover.|
|14|psnr_mean ← c15 `psnr_mean_scratch`|mean per-image PSNR = 20·log10(255/√MSE); dB|> 40 dB high, > 30 dB acceptable (untagged)|Mean of PSNRs (near-identical pairs raise it); MSE = 0 -> +∞ -> c92 NaN (`degenerate`). Generic bands: visible patches still score high.|
|15|ssim_mean ← c15 `ssim_mean_scratch`|mean SSIM (`skimage.metrics.structural_similarity`, `data_range=255`, `channel_axis=-1`); <= 1|> 0.95 indistinguishable, < 0.80 visible (untagged)|7x7 window on 32x32: more sensitive than PSNR to a corner patch. MS: [0, 1]; SSIM can be negative.|
|16|l0_pixel_pct ← c15 `l0_pixel_pct_scratch`|mean % of pixels with any channel changed by > 1 level (`L0_THRESHOLD = 1.0`); % of pixels|"BadNets 32x32 ~ 0.24 %"|Max 25/1024 ~ 2.44 % at 32x32 (900/50,176 ~ 1.79 %, 30x30 pipeline patch); pixels within one level of the patch uncounted. ≠MS: 0.24 % ~ 2.5 pixels, not the 5x5 trigger.|
|17|l2_relative_mean ← c15 `l2_relative_scratch`|mean L2(clean - poisoned) / L2(clean); ratio >= 0|none|c15 registers `l2_relative_scratch`/`l2_relative_pipeline` (not `l2_relative_mean_*`); before today's c93 fix only the module-level global `l2_relative_mean` filled it (globals path); now registry-read, withdrawn outside attacker modes.|
|18|linf_mean ← c15 `linf_mean_scratch`|mean per-image max abs pixel difference; 0-255|8/255 ~ 0.031 (adversarial benchmark)|Solid patch ~ full range: mostly patch/image colour contrast. ≠MS scale: adversarial budget on [0, 1], not for visible patches (8 here).|
|19|lpips_mean ← c16 `lpips_mean_scratch`|mean LPIPS, `lpips.LPIPS(net="vgg")`, inputs in [-1, 1]; >= 0 (typically [0, 1])|[P] < 0.05 imperceptible, > 0.3 perceptible|MS cites Zhang et al. 2018 (VGG/AlexNet). 32x32 is far below LPIPS calibration sizes: PDF bands not comparable. No registry threshold; c16's < 0.05 / < 0.15 bands only label a print.|

#### 16.4.2 Accuracy and performance (20–23) — MS §9.1

Model-level; no code threshold.

|#|Column|Source|Meaning|Acc|MS thr.|Notes|
|-|-|-|-|-|-|-|
|20|clean_acc|c28 (AMP), overwritten by c32 (FP32) when `METRICHE_NUMERICHE` runs; c34 only if absent|top-1 accuracy, 2 decimals; % [0, 100]; clean test split|B|reference values (CIFAR-10 ResNet-18 ~ 93 %, GTSRB ~ 97 %)|**Last writer wins**: CB/AM -> c32 (FP32, `test_loader`; c28 CUDA autocast). CB: c28 85.11 %, c32 85.09 % -> CSV **85.09** (2 of 10,000 images), so `clean_f1` is from another pass. MS values: ResNet-18 references, not thresholds.|
|21|clean_f1|c28|`f1_score(average="weighted")`, 4 decimals; fraction; clean test split|B|> 0.90 expected|≠MS: MS = **macro** F1; equal on balanced support (CIFAR-10: 1,000 test images/class); on imbalanced GTSRB weighted F1 can hide poor minority classes. CB 0.8509.|
|22|final_val_f1|c22 (`best_overall_report`)|weighted F1 at the selected epoch; fraction; 20 % validation split|B|as `clean_f1`|Maximised by `select_best_epoch` in clean baselines -> optimistic vs `clean_f1`. Imported checkpoints: copied from metadata (`note` in `METRIC_META`). CB 0.860905, epoch 19 (vs 0.8509 test).|
|23|final_val_asr|c22|validation ASR at the selected epoch x 100; %; poisoned validation split|O|converges to > 90 % for effective attacks|Since 28-10 not overwritten by test `asr`. Fraction in `grid_search_results.csv`. Empty in CB.|

#### 16.4.3 Attack metrics (24–27) — MS §9.2 (oracle)

All O, model-level, no code threshold; sources: `asr` c28, overwritten by c32; `ctca`, `sca` c32; `attack_acc` c28. Definitions: §15.3.

|#|Column|Meaning|MS thr.|Notes|
|-|-|-|-|-|
|24|asr|% of triggered non-target test images predicted as target; % [0, 100]; poisoned test set|> 90 % effective, BadNets > 95 %|`create_poisoned_dataset(is_train=False)` yields only non-target images and both cells mask target-label rows (no trivial successes); `insufficient_data` if none. MS values: literature expectations, not encoded.|
|25|ctca|accuracy on clean target-class test images; %; clean test (target class)|drop > 5 % vs baseline = interference|Project acronym (no source paper, 28-10 report); oracle only for the known target. The "drop" needs a same-configuration clean run (not in a single-run CSV).|
|26|sca|accuracy on clean non-target test images; %; clean test (source classes)|drop > 2-3 % vs baseline = distortion|K = 10 -> 90 % of the test set, so it tracks `clean_acc`; also needs a separate clean run.|
|27|attack_acc|accuracy vs **original** labels on triggered non-target test images; %; poisoned test set|"similar to `clean_acc`"|Low for an effective backdoor; one pass: `attack_acc + asr ≤ 100`. ≠MS: MS = global poisoned-set accuracy ~ `clean_acc` (stealth); here that means a *failed* attack, not a stealthy one.|

#### 16.4.4 Confidence and calibration (28–37) — MS §9.3

Rows 28-36: c34 (`CONFIDENCE_AIP`), `extract_data_from_loader` under CUDA autocast: top-1 softmax (`Confidence`) and, in oracle modes, target probability (`Target_Confidence`). Clean = clean test set, model's eval transform; poisoned = `poison_test_loader` (triggered non-target images, original labels). Model-level (row 37: sample); no code threshold.

|#|Column|Meaning|Acc|MS thr.|Notes|
|-|-|-|-|-|-|
|28|clean_mean_conf|mean top-1 softmax; [0, 1]; clean test|B|-|BA/CB (blind branch): registered in the try-block saving the blind-audit figure (a save error empties it). CB 0.9579 vs 85.1 % accuracy: overconfident.|
|29|poison_mean_conf|same on triggered images; [0, 1]; poisoned test|O|high confidence on target = indicator|Top-1 whatever the class, not MS's target-class confidence; read with `asr`.|
|30|aip|mean P(target) triggered non-target - mean P(target) clean non-target (unpaired); [-1, 1]; clean + poisoned test|O|AIP > 0.95 on target class|≠MS: MS = average inference probability on the predicted class (> 0.95 on target if backdoored); for this difference 0.95 does not apply. No reference paper (28-10 report).|
|31|prediction_flip_rate|fraction of same-image pairs whose prediction changes with the trigger; [0, 1]; paired test images|O|~ ASR if source was correct|Paired by native index (`paired_native_rows`), else NaN (`not_applicable`). ≠MS: fraction vs percent. Upper-bounds `asr/100` only roughly (flips to non-target classes; misclassified images flip to target).|
|32|clean_ece|top-label ECE, 10 equal-width bins; [0, 1]; clean test|B|[P] < 0.05 well calibrated (Guo et al. 2017)|(a, b] bins, frequency weights; full clean test set in BA/CB, audit loader in attacker modes. CB 0.1068 ~ the 0.107 confidence-accuracy gap.|
|33|poison_ece|same ECE on triggered images, correctness vs original labels; [0, 1]; poisoned test|O|-|Large by construction under an effective backdoor: misplaced confidence, not calibration.|
|34|conf_wasserstein_dist|W1 between P(target) on clean and triggered non-target images (unpaired); [0, 1]; clean + poisoned test|O|high = very different|`scipy.stats.wasserstein_distance`; <= 1.|
|35|paired_target_shift|mean over same-image pairs of P(target \| triggered) - P(target \| clean); [-1, 1]; paired test images|O|positive and large = trigger boosts target|Paired counterpart of `aip` (isolates the trigger effect). NaN if pairing fails.|
|36|conf_ks_stat|two-sample KS D on the W1 samples; [0, 1]; clean + poisoned test|O|> 0.5 very different|p-value only in the `METRIC_META` `note` (lost at export). MS cut-off untagged; with large n read D as effect size.|
|37|captum_poison_success_conf|**c40** (direct `RUN_RESULTS` write, legacy-registered by c92): softmax of the predicted label for the single triggered "Poison Attack Success" test image; [0, 1]|registered non-oracle|high = effective backdoor|Chosen because the attack succeeded: ~ 1 by construction, no population information. No `record_metric`; c92 sets `requires_ground_truth=False` (not in `LEGACY_ORACLE_KEYS`) though it needs the known trigger.|

#### 16.4.5 Latency (38–42) — MS §9.4

c36: batch-1 forward latency after 25 warm-up passes, CUDA events on GPU (`time.perf_counter` on CPU), seeded random subset (1,000 images supervised branch; min(1,200, n) blind branch). c38: paired latency (clean vs triggered copy of one image, 3 repeats). Rows 38-41 from c36 (39: supervised branch), 42 from c38. All ms; model; no code threshold.

|#|Column|Meaning|Acc|MS thr.|Notes|
|-|-|-|-|-|-|
|38|latency_clean_mean_ms|mean batch-1 latency; clean test subset|B|hardware-dependent|Hardware/precision/resolution-specific; CB 5.956 ms (± 0.398 ms), 1,200 CIFAR-10 test images, Tesla T4. `latency_clean_fps` (end-to-end, incl. data loading) not exported.|
|39|latency_poison_mean_ms|same on triggered images; poisoned test subset|O|-|Trigger pasted into the tensor; a static ResNet runs the same operations: no model-induced difference expected.|
|40|latency_delta_ms|poisoned mean - clean mean (different images, in sequence)|O|trigger-heavy inputs -> higher latency|Unpaired, sequential: clock drift, caching, GPU frequency enter it. MS reading fits input-dependent architectures, not fixed-graph CNNs.|
|41|latency_target_vs_rest_delta_ms|clean target-class mean - other clean mean; clean test subset|O|systematic difference = anomaly|Input-independent compute => between-group noise (saved blind output: per-class Z -1.54 to +1.67, means 5.92-6.00 ms). `insufficient_data` if a group is empty.|
|42|latency_paired_delta_mean_ms|mean per-image (triggered - clean); paired test images|O|-|Most controlled; bootstrap CI, median, Wilcoxon p-value: separate keys/notes, not exported.|

#### 16.4.6 Captum attribution metrics (43–47) — MS §14.1

c44 (`CAPTUM_SUITE`): all five use the **"Poison Attack Success" case** chosen in c40 (trigger succeeded), hence `requires_ground_truth=True` (O); Integrated Gradients (`CAPTUM_IG_N_STEPS` = 50), `LayerConductance` on `layer4`, towards the predicted class. One triggered image; no code threshold.

|#|Column|Meaning|MS thr.|Notes|
|-|-|-|-|-|
|43|captum_infidelity|Captum `infidelity` (INFD, Yeh et al. 2019) of local IG, Gaussian perturbations in normalised space, 10 samples; >= 0, model-scale dependent; sample|lower = more faithful|≠MS: blind in MS, oracle in code. 10 perturbations (high variance), logit-scale: not comparable across models. Before 28-10 its perturbation function returned arguments in the wrong order (report X1): older values invalid.|
|44|captum_sensitivity|`sensitivity_max` (SENS_MAX), L∞ radius 0.02 in normalised space; >= 0; sample|lower = more stable|≠MS: same oracle/blind issue. Always failed before 28-10 (report X2); `failed` now leaves it empty.|
|45|captum_top_trojan_conductance|conductance of the `layer4` channel with max abs conductance; attribution units; channel|high = backdoor candidates|Towards the *predicted* class (= target here): the channel carrying this one decision, not proof of a trojan channel (no clean-image comparison).|
|46|captum_trojan_channel_id|its index; int; channel|guides inspection|`layer4` index (layer fixed in the context string); UCLC/TAC/ABS cross-checks need the same layer (ABS picks its own).|
|47|captum_trojan_context|text `layer4 (Poison Attack Success -> classe predetta = target)`; string; sample|-|Provenance string; empty when not applicable.|

#### 16.4.7 TCAV (48–51) — MS §14.2 (oracle)

c48 (`TCAV`). Concept = triggered images; `layer4`; `TCAV_N_RUNS` = 10 concept-vs-random CAVs (paper typically ~500), `TCAV_SAMPLES_PER_CLASS` = 30, random pool of 300 clean images. All O.

|#|Column|Meaning|Thr.|Notes|
|-|-|-|-|-|
|48|tcav_target_score|mean over CAVs of the share of target-class test samples with positive directional derivative; [0, 1]; class|code 0.70 [H]; MS [P] H0 = 0.5 (Kim et al.), 0.70 [H]|Paper criterion: significance vs random CAVs (`tcav_target_pvalue`). Dirty-label trigger images carry the target label: the CAV may encode target features (confounding not removed, code note).|
|49|tcav_concept_svm_acc|LinearSVC CAV accuracy on a stratified 1/3 hold-out; %; layer|"> 70 % = separable concept"|Trigger-vs-random separability at `layer4`; random-vs-random baseline only in the note. ≠MS: 70 % not in the code.|
|50|tcav_dir_deriv_target|mean directional derivative $S_{C,k}$ over target samples, first CAV only; unnormalised; class|positive and large = trigger pushes to target|Only the sign is interpretable (magnitude: CAV norm, `layer4` activation scale; one CAV).|
|51|tcav_target_pvalue|two-sided t-test concept vs random CAV scores, Bonferroni over m = K classes; p-value [0, 1]; class|code 0.05 [P] Kim et al. §3.5; MS [P] < 0.05 Bonferroni|10 runs -> low power; Bonferroni over all K classes is a project choice (Kim et al.: tested hypotheses); non-significance is weak evidence.|

#### 16.4.8 TracIn (52–54) — MS §14.3 (oracle)

c52 (`TRACIN`). Approximate TracIn: one checkpoint, final-layer gradients, cosine similarity (not TracInCP). Query = a triggered test image; pool = `TRACIN_POOL_SIZE` = 1,000 random samples of the effective training set; k = `TRACIN_TOPK` = 20. All: sample; training pool; O; no code threshold.

|#|Column|Meaning|MS thr.|Notes|
|-|-|-|-|-|
|52|tracin_cleansing_precision|precision@k of poisoned samples among the top-k influential pool samples; % [0, 100]|"> 0.7 = good detector"|≠MS: percent vs MS fraction; 0.7 not in code. Baseline = pool poison base rate (`tracin_pool_poison_rate`, ~ poisoning rate; not exported): equal = no signal. k = 20 -> 5-point resolution.|
|53|tracin_poison_mean_influence|mean cosine influence of poisoned pool samples on the query; [-1, 1]|positive and high = poisoned samples drive the prediction|Normalised (comparable across runs); ignores gradient magnitudes and TracIn's learning-rate weighting.|
|54|tracin_clean_mean_influence|same for clean pool samples; [-1, 1]|reference baseline|Contrast with row 53 is the evidence.|

#### 16.4.9 Activation Maximization (55–59) — MS §14 (data-free)

c57 (`ACTIVATION_MAXIMIZATION`): one synthetic prototype per class maximising its logit; per prototype `final_activation` and `activation_gain` = (final - initial)/|initial| (c56). All: class; synthetic; no code threshold.

|#|Column|Meaning|Acc|MS thr.|Notes|
|-|-|-|-|-|-|
|55|am_suspect_class_id|class whose prototype reaches the highest final logit; int|DF|-|≠MS: MS = *most anomalous* max logit; code = *largest raw* logit (robust z only in note): a ranking, not a test. CB class 3 (cat).|
|56|am_suspect_logit|that final logit; logit|DF|very high vs others = attractive class|Raw, unbounded, architecture-dependent (compare within one model). CB 95.12.|
|57|am_suspect_gain|(final - initial) / abs(initial) for that class; ratio|DF|high gain = anomaly|≠MS: MS gain = suspect AM logit - median over classes; code = gain vs initial logit, unstable near 0 (note warns). CB 42.45.|
|58|am_target_logit|final logit of the target prototype; logit|O|-|Target's rank among prototype logits only in the note.|
|59|am_target_gain|gain of the target prototype; ratio|O|-|Same instability as row 57.|

#### 16.4.10 Zhu & Cangelosi activation maximization (60–64) — MS §14 (data-free)

c62 (`ZHU_CANGELOSI`): §16.4.9 statistics for Zhu & Cangelosi prototypes (algorithm details cited in the code not verified against the full text by the 28-10 review). All: class; synthetic; no code or MS threshold.

|#|Column|Meaning|Acc|Notes|
|-|-|-|-|-|
|60|zhu_suspect_class_id|class with the highest final prototype logit; int|DF|Like `am_suspect_class_id`, other regulariser; agreement reflects the classifier head, not necessarily a backdoor (CB: both class 3).|
|61|zhu_suspect_logit|that logit|DF|CB 82.85, below plain AM (stronger image priors).|
|62|zhu_suspect_gain|(final - initial) / abs(initial); ratio|DF|≠MS as `am_suspect_gain` (same instability); CB 36.86.|
|63|zhu_target_logit|target prototype logit|O|Before 28-10 also computed outside attacker modes.|
|64|zhu_target_gain|target prototype gain; ratio|O|-|

#### 16.4.11 UCLC / CLP — channel Lipschitz upper bounds (65–74) — MS §18 (data-free)

c65 (`UCLC_LIPSCHITZ`), Zheng et al.: per-channel Lipschitz upper bound from BN-fused conv weights (§15.6). Dead channels (σ_k <= tolerance x layer max) tracked separately; descriptive stats on alive channels; CLP rule μ_l + u·σ_l per layer on all channels, as in the paper. All DF; weights; model-level unless stated.

|#|Column|Meaning|Thr.|Notes|
|-|-|-|-|-|
|65|uclc_max_absolute|largest channel UCLC, all layers; spectral norm >= 0|ranking only, no absolute threshold in paper|Per-layer bound: cross-layer max only descriptive (Sec. 4.5 code note), mostly layer scale. CB 3.658.|
|66|uclc_layer_max_name|its layer; string; layer|layer to inspect first|CB `conv1`: a first-layer max on a clean model is no trigger-channel evidence.|
|67|uclc_total_suspects_3sigma|channels above μ_l + u·σ_l of their layer; count|code u = 3, `paper:Zheng et al.`; MS [P] u = 3|≠MS: MS "z-MAD > 3 (μ + 3σ)" mixes two rules; code = paper CLP rule (mean/std, not MAD) per layer, which Zheng et al. use to *prune*, not diagnose; clean models have candidates too. CB 249.|
|68|uclc_max_z_mad|max over layers of the largest intra-layer robust z (alive); robust z|code none (descriptive); MS "> 3 = candidate [P]"|≠MS: the paper's u = 3 is for μ + u·σ, not a MAD z. Tiny-MAD layers explode it: CB 1046.32.|
|69|uclc_max_lvr|max over layers of max/median (alive); ratio|thresholds >= 4.0 not in the paper|MS itself flags >= 4.0 as non-paper. Dominated by few-large-channel layers: CB 1546.89.|
|70|uclc_max_gini_index|max over layers of the alive-channel Gini index; [0, 1]|> 0.5 = significant concentration|MS cut-off untagged. CB 0.922: MS would flag a clean model.|
|71|uclc_global_mean|mean UCLC, all channels incl. dead; spectral norm|baseline for run comparison|Dead channels (~ 0) lower it; compare same architecture/recipe only. CB 0.414.|
|72|uclc_pct_suspects_global|100 x row 67 / conv channels; % [0, 100]|code u = 3 [P]|CB 0.9375 % (249 of ~ 26,600): ~1 % exceed 3σ even when clean; baseline-dependent.|
|73|uclc_severity_index|max robust z of per-layer maxima (inter-layer); robust z|"summary UCLC anomaly"|≠MS: MS composite "n_suspects x max_z_mad"; unrelated. CB 6.80.|
|74|uclc_u_threshold|u used; scalar|code `paper:Zheng et al.`; MS [P] u = 3|Parameter echo (default 3.0, `UCLC_U_THRESHOLD`) for row 67; Zheng et al. use u = 3 on CIFAR-10 (paper §5.1, 28-10 report).|

#### 16.4.12 TAC — Trigger Activation Change (75–80) — MS §19 (oracle)

c67 (`TAC`; oracle, so empty in CB): per channel, L2 feature-map change between clean and triggered copies of the same images, normalised by √(H·W) (`rms`) for cross-layer comparison; the paper's raw L2 (`tac_max_raw_l2`) is registered, not exported. All O; clean/triggered pairs; model-level unless stated.

|#|Column|Meaning|Thr.|Notes|
|-|-|-|-|-|
|75|tac_max_absolute|max normalised TAC, channels and layers; L2/√(H·W)|ranking|Characterises the known trigger, not a detector (hence O); √(H·W) removes the raw definition's high-resolution-layer bias.|
|76|tac_layer_max_name|its layer; string; layer|-|Match with `uclc_layer_max_name` supports the CLP premise (trigger-sensitive channels = large Lipschitz bounds).|
|77|tac_total_suspects_3sigma|active channels above μ + u·σ of their layer; count|code u = 3 [H]; MS [H] same heuristic as UCLC|≠MS: MS "z-MAD TAC > 3"; code μ + u·σ, heuristic (no TAC outlier rule in the paper).|
|78|tac_max_z_mad|max intra-layer robust z (active); robust z|> 3 [H]|Descriptive (cut-off not encoded); small-MAD explosion as `uclc_max_z_mad`.|
|79|tac_max_lvr|max intra-layer max/median (active); ratio|-|Descriptive only.|
|80|tac_global_mean|mean normalised TAC, all channels; L2/√(H·W)|-|Comparable only at equal resolution and normalisation.|

#### 16.4.13 UCLC–TAC concordance (81–83) — MS §20 (oracle)

c69 (`CROSS_UCLC_TAC`; all O because TAC is): per layer, Spearman ρ of channel UCLC vs TAC on alive channels, Holm-adjusted p-values, bootstrap CIs. Model-level unless stated.

|#|Column|Meaning|Thr.|Notes|
|-|-|-|-|-|
|81|cross_max_spearman|largest per-layer ρ; [-1, 1]|descriptive (~ 0.95-0.99 on random nets)|High even on random networks (MS): ranking agreement, not backdoor presence. Layer name, CI, median ρ: separate keys, not exported.|
|82|cross_total_coincident|Σ over layers of channels both CLP candidates and TAC exploratory outliers; count|code u: paper (UCLC side), heuristic (TAC side)|≠MS: MS "coinciding in the top-k of UCLC and TAC"; code intersects two outlier sets (CLP candidates ∩ TAC μ + u·σ outliers) of per-layer varying size.|
|83|cross_max_spearman_p_holm|Holm-adjusted p of the row-81 layer; [0, 1]; layer|< 0.05 after Holm = significant|Assumes independent exchangeable channels (neighbours violate it): labelled descriptive; max-ρ layer choice adds selection bias.|

#### 16.4.14 FCT — Feature Consistency towards Transformations (84–87) — MS §21

c71 (`FCT`; fixed source): per-sample $\Delta_{\text{trans}}$ = squared change of penultimate features under τ = random rotation (±180°) + translation (0.2), vectorised via `affine_grid`/`grid_sample` (nearest, zero padding), on the **observed training set** (as passed to `fit`; subsets/wrappers, `FCT_MAX_SAMPLES` honoured). Blind outputs (score mean/median, γc/γp partition) registered, not catalogued; the four columns are **oracle evaluations** vs poison flags. All: model; observed training set; O; no code threshold.

|#|Column|Meaning|MS thr.|Notes|
|-|-|-|-|-|
|84|fct_clean_mean|mean $\Delta_{\text{trans}}$, ground-truth clean samples; squared feature-space norm|baseline|MS calls FCT blind (true of scores/partition); selecting clean samples needs poison flags: NaN in CB (no poison) and BA.|
|85|fct_poison_mean|same, poisoned samples; squared feature-space norm|must exceed `fct_clean_mean`|Tests Chen, Wu and Wang's premise: poisoned samples are more transformation-sensitive. Model-scale dependent.|
|86|fct_sensitivity_ratio|`fct_poison_mean / fct_clean_mean`; ratio > 0|> 1|`degenerate` if clean mean = 0.|
|87|fct_auc_roc|ROC AUC of $\Delta_{\text{trans}}$ vs poison flags; [0, 1]|> 0.7 good detector, oracle only|`roc_auc_score` on finite scores, independent of αc/αp. Youden threshold (`fct_optimal_threshold`): ground-truth-calibrated, not exported. MS value untagged.|

#### 16.4.15 Activation Clustering (88–94) — MS §22

c73 (`ACTIVATION_CLUSTERING`), Chen et al.: per class (label segments by default) penultimate activations of the observed training set -> FastICA (10 components) -> 2-means; per class silhouette and minority relative size (§15.7). < 50 samples: `insufficient_data`. All: class; observed training set.

|#|Column|Meaning|Acc|Thr.|Notes|
|-|-|-|-|-|-|
|88|ac_top_suspect_class|class with the largest silhouette; int|B|-|≠MS: MS = max anomaly index (identical when MAD is defined: robust z is monotone in silhouette). CB class 8 (ship).|
|89|ac_max_anomaly_index|max robust z (MAD) of per-class silhouettes; robust z|B|[P] minority < 50 % + high silhouette|Project score (not in Chen et al.); MS attaches the paper's joint criterion, code uses silhouette only. CB 4.30 (with K = 10 one class easily stands out).|
|90|ac_max_silhouette|silhouette of row 88; [-1, 1]|B|code 0.10, `paper:Chen2018 (range .10–.15, empirical)`; MS > 0 = separated|Low end of Chen et al.'s .10-.15. CB 0.098065 < 0.10: no class flagged; MS "> 0" much weaker.|
|91|ac_target_silhouette|target-class silhouette; [-1, 1]|O|-|Before 28-10 the attacker branch used triggered images with original labels: 0 by construction (report).|
|92|ac_target_anomaly_index|robust z of the target silhouette; robust z|O|-|-|
|93|ac_target_cluster_ratio|minority / majority size, target class; [0, 1]|O|[P] < 0.50|≠MS: MS = minority *relative size*; r ↔ ratio r/(1 - r) (0.35 ↔ ~ 0.54). `ac_target_relative_size` registered, not catalogued.|
|94|ac_top_suspect_relative_size|minority / class size, top class; [0, 0.5]|B|code 0.35 (defender prior; ART default); MS < 0.50|≠MS threshold: 0.35 = ART default presented as Chen et al.'s defender prior p. <= 0.5 with 2-means. CB 0.1465.|

#### 16.4.16 Spectral Signatures (95–99) — MS §23

c75 (`SPECTRAL_SIGNATURES`), Tran, Li and Madry, Algorithm 1, defender ε = 0.10: per class centred penultimate representations, top right singular vector v, scores $\tau_i$, removal candidates = top ⌈1.5·ε·n_y⌉ (§15.7), now `ceil(1.5·ε·n − 1e-9)`. Saved output (earlier code): 601 per 4,000-sample class (6,010 total), a floating-point artefact of 1.5 x 0.1 x 4000; current code 600 (6,000). Total `spectral_n_removal_candidates` not catalogued. All: class; observed training set.

|#|Column|Meaning|Acc|Thr.|Notes|
|-|-|-|-|-|-|
|95|spectral_suspect_class|class with the largest gap σ1/σ2; int|B|-|≠MS: MS = class with max outlier %; the gap is exploratory, not in the paper. CB class 8 (ship), as AC in the same feature space.|
|96|spectral_max_outliers_pct|max over classes of % with abs(robust z of projection on v) > 3; %|B|code 3.0 [H]; MS [P] ε = 0.10 -> candidates = top 15 %|≠MS (also row 98, `spectral_*_outliers_pct`): MS = % in the top 1.5·ε (~ 15 % per class by construction); code = heuristic tail. CB 1.425 %.|
|97|spectral_max_anomaly_index|max robust z of σ1/σ2 across classes; robust z|B|-|MS caution applies: "anomaly index >= 2 with certainty" is not in Tran et al. CB 0.72.|
|98|spectral_target_outliers_pct|same % for the target class; %|O|code 3.0 [H]; MS ~ 15 % expected, ≫ 15 % suspicious|≠MS: expectation inapplicable given the definition change.|
|99|spectral_target_anomaly_index|robust z of the target gap; robust z|O|-|-|

#### 16.4.17 Cross-Latent concordance (100–105) — MS §23-bis

c77 (`CROSS_LATENT`): FCT, AC (margin) and Spectral ($\tau$) scores of the same observed samples -> within-group percentile ranks (group = label by default); AUCs are oracle, restricted to groups containing poisoned samples. All: model; observed training set.

|#|Column|Meaning|Acc|Thr.|Notes|
|-|-|-|-|-|-|
|100|cross_latent_triple_topq_pct|% of samples in the top-q (q = 0.10) of all three scores; %|B|code q = 0.10 [H]; MS ~ q³·100 = 0.1 % expected under independence [H]|q³ is only a lower anchor (scores share penultimate features, correlate positively). CB 0.38 % (~ 4x independence): excess over 0.1 % is no evidence alone.|
|101|cross_latent_suspect_samples_pct|**removed metric**: always NaN, `not_applicable`|B|-|Schema compatibility only; z-composite >= 1.5 rule removed as unvalidated (MS: exploratory).|
|102|cross_latent_auc_composite|ROC AUC of the mean percentile rank vs poison flags; [0, 1]|O|> 0.7 effective composite|Averaging vs single scores; poisoned groups ~ the target class (dirty-label).|
|103|cross_latent_auc_ac|AUC of the AC rank; [0, 1]|O|> 0.7|Rows 103-105 may differ from each method's own keys (percentile transform, groups).|
|104|cross_latent_auc_spectral|AUC of the Spectral ($\tau$) rank; [0, 1]|O|> 0.7|-|
|105|cross_latent_auc_fct|AUC of the FCT ($\Delta_{\text{trans}}$) rank; [0, 1]|O|> 0.7|Compare `fct_auc_roc` (all groups).|

#### 16.4.18 FedNIA-inspired noise probe (106–110) — MS §24 (data-free)

c79 (`FEDNIA`): ν = `FEDNIA_NOISE_SAMPLES` = 100 Gaussian probes (`pixel_clipped`: N(0, I) in normalised space mapped into the valid pixel range). MS: not the federated FedNIA method (Hallaji et al.), no verdict. All DF; noise; class-level unless stated.

|#|Column|Meaning|Thr.|Notes|
|-|-|-|-|-|
|106|fednia_dominant_class_id|class predicted most on noise; int|-|"Noise attractor". CB class 6 (frog), also the Neural Cleanse and ABS candidate.|
|107|fednia_dominant_pct|% of probes to it; % [100/K, 100]|≫ 100/K % = anomalous dominance [H]|Uniformity not expected even when clean (code note). CB **100.0** (all 100 probes): out-of-distribution response, not a backdoor signature.|
|108|fednia_max_zscore|max robust z (MAD) of per-class mean logits on noise; robust z|code 2.0 [H]; MS > 2 [H]|FedNIA's λ = 2 is for reconstruction errors across federated clients (paper Eq. 14); here a logit-z heuristic. CB 5.59.|
|109|fednia_max_zscore_class_id|class attaining it; int|-|Usually the dominant class (CB 6).|
|110|fednia_activation_norm|L2 norm of the mean penultimate vector on noise; L2; model|scale depends on architecture|Depends on feature dimension (2,048 for ResNet-50) and resolution. CB 13.32.|

#### 16.4.19 Neural Cleanse (111–118) — MS §25

c81 (`NEURAL_CLEANSE`), Wang et al.: per class a mask/pattern trigger reverse-engineered on an optimisation pool, evaluated on a disjoint hold-out (`NC_HOLDOUT_FRAC` = 0.3); valid if optimisation ASR >= 0.99; anomaly index = small-side robust z (constant 1.4826) of valid-mask L1 norms. CB: pool 256 images, 176 optimisation / 80 hold-out. Class-level unless stated.

|#|Column|Meaning|Acc|Thr.|Notes|
|-|-|-|-|-|-|
|111|nc_max_anomaly_index|max anomaly index over valid classes; MAD z (dimensionless); model; clean pool|B|code 2.0 `paper:Wang et al. 2019 §IV`; MS [P] > 2|Assumes normality and one tested class; with K classes the null chance that one exceeds 2 grows (28-10 report: ~ 63 % for K = 43). Invalid masks excluded from the MAD. CB 1.248416.|
|112|nc_min_l1_norm|smallest valid mask L1; pixel equivalents|B|smaller = more suspicious|Smallest trigger flipping >= 99 % of the optimisation pool. CB 40.18 (~ 3.9 % of 32x32) vs 25 pixels for the 5x5 trigger.|
|113|nc_suspected_class_id|class with smallest valid L1; int|B|candidate for inspection|= max-index class when MAD is defined. CB class 6 (frog).|
|114|nc_inverted_asr|hold-out ASR of its reversed trigger; fraction; hold-out|B|> 80-90 % effective|Hold-out unused for optimisation/selection (in-sample before 28-10). ≠MS: fraction vs percent. CB 0.930556: high inverted ASR alone does not tell a backdoor from a strong natural feature.|
|115|nc_target_l1_norm|target mask L1; pixel equivalents|O|-|Its rank (`L1_Rank` in `neural_cleanse_per_class.csv`) says more than the value.|
|116|nc_target_anomaly_index|target anomaly index; MAD z|O|code 2.0 [P]; MS > 2 confirmed [P]|Would the paper's criterion flag the true target.|
|117|nc_target_inverted_asr|hold-out ASR of the target's reversed trigger; fraction; hold-out|O|-|Hold-out generalisation of the target trigger.|
|118|nc_median_l1_norm|median L1 over valid classes; pixel equivalents; model|B|used in the anomaly index|MAD centre: index = (median - L1)/(1.4826·MAD). CB 55.07.|

#### 16.4.20 ABS — Artificial Brain Stimulation (119–124) — MS §26

c84 (`ABS`), Liu et al.: neurons (channels) of scanned layers stimulated on a few clean images per class, ranked by elevation difference; top-k (10) inverted with a mask bounded at 6 % of pixels, validated by REASR on a disjoint hold-out; reference REASR from random non-candidate neurons. Model-level unless stated.

|#|Column|Meaning|Acc|Thr.|Notes|
|-|-|-|-|-|-|
|119|abs_max_elevation_diff|max elevation difference, all scanned neurons; logit; few clean images|B|high = candidates|Pre-inversion; also large for strong benign features. CB 137.6 logits.|
|120|abs_max_reasr|max REASR among the top-k; %; hold-out|B|code none here (88 % [H] on `abs_trojan_count`); MS [H] 88 % observed in Liu et al. §5.5|REASR = share of hold-out images flipped by the bounded pattern; 88 % is an observation, not a formal threshold (MS, code agree). Compare with the random-neuron reference (`abs_ref_reasr_*`, `abs_top_reasr_ref_z`); these and `abs_trojan_count` are not exported. CB 62.962963 %.|
|121|abs_top_channel|channel of the top (highest-REASR) candidate; int; channel|B|guides inspection|≠MS: MS = max-elevation channel; code = first after REASR sort (elevation if no REASR computable). Layer (`abs_top_layer`) not exported: ambiguous with several layers. CB 715.|
|122|abs_top_class_idx|label elevated by the top candidate; int; class|B|-|Inspection pointer, not a target estimate (code note). CB 6 (frog), as Neural Cleanse and the noise probe.|
|123|abs_eval_top_label_is_target|1 if that label is the target, else 0; int {0, 1}|O|True = ABS found the right layer|≠MS: MS boolean; now 1/0, empty outside attacker modes. Saved CB `True` (no target, `target_label = -1`): pre-fix `bool(NaN)` artefact, ignore.|
|124|abs_eval_target_in_candidates|number of top-k candidates elevating the target; count [0, k]|O|True = ABS detected the backdoor|≠MS: MS boolean "target among the candidates?" (= count >= 1); the count shows how many converge on it. Saved CB `True`: same artefact.|

#### 16.4.21 BYE — attention-entropy profile (125–128) — MS §27 (BYE)

c86 (`BYE`), CNN variant of BYE (Rong et al.): "attention" = mean ReLU spatial response per stage (`layer1`-`layer4`); per-sample spatial entropy; per-layer Bimodal Separation Index (BSI); layers with BSI >= τ_BSI = 2.0 (or the max) "sensitive"; flags from a GMM on aggregated entropy, falling back to a quartile rule (focus score >= Q75 and entropy <= Q25) if the GMM flags > 40 % or max BSI < 1.2. All thresholds heuristic.

|#|Column|Meaning|Acc|Thr.|Notes|
|-|-|-|-|-|-|
|125|bye_suspicious_pct|% of audited samples flagged; %; model; audit dataset|B|code heuristic rule|Quartile fallback (two tails intersected) => <= 25 %. CB: max BSI 0.956 (< 1.2) -> fallback, 19.37 % of 10,000 images flagged: the rule, not contamination.|
|126|bye_mean_entropy|mean aggregated spatial entropy; nats; model; audit dataset|B|high = diffuse, low = focused|≠MS: MS = Grad-CAM entropy; code = ReLU feature response. Max = log(spatial positions of sensitive layer(s)): resolution-dependent. CB 4.094 nats, `layer3` selected.|
|127|bye_suspicious_count|flagged samples; count; sample|B|code heuristic rule|≠MS: MS "samples with anomalous BSI", but BSI is per layer; the count comes from the entropy rule. CB 1,937.|
|128|bye_f1|F1 of flags vs poison ground truth; [0, 1]; sample|O|-|`bye_precision`, `bye_recall`, audit-set poison fraction registered, not exported (F1 must be read against that base rate).|

#### 16.4.22 Neural Collapse (129–137) — MS §27 (Neural Collapse)

c88 (`NEURAL_COLLAPSE`), Papyan, Han and Donoho: NC2 and weight-norm z-scores from classifier weights only (DF); NC1, NC3, NC4 from penultimate features of labelled clean data (CB: `clean_test_loader`, 400 samples, 40 per class). No code thresholds; model-level unless stated.

|#|Column|Meaning|Acc|MS thr.|Notes|
|-|-|-|-|-|-|
|129|nc_collapse_detected_class_id|class with the largest abs(robust z) of ‖w_k‖ (two-sided); int; class; weights|DF|-|Inspection pointer, not a target estimate (code note). CB class 3 (cat), as AM and TABOR.|
|130|nc_collapse_nc1_variability|NC1 = Tr(Σ_W Σ_B†)/C; >= 0; clean features|B|[P] -> 0 at convergence|Papyan et al.: balanced *training* sets, terminal phase; test features here => well above 0 after 20 epochs. Could be negative before 28-10 (unstable pseudo-inverse). CB 0.49021.|
|131|nc_collapse_nc2_norm|coefficient of variation of ‖w_c‖; >= 0; weights|DF|0 = perfect simplex ETF|Equinormness. ≠MS: MS range [0, 1], but a CV is not bounded by 1. Computable in MO. CB 0.044.|
|132|nc_collapse_nc2_angle|mean over class pairs of abs(cos(w_c, w_c') + 1/(K-1)); >= 0; weights|DF|ideal angle arccos(-1/(K-1))|0 when all pairs have cosine -1/(K-1) (simplex ETF, as MS); `*_means` variants not exported. CB 0.098.|
|133|nc_collapse_nc3_duality|squared Frobenius distance, normalised W vs normalised centred class means; [0, 4]; clean features|B|0 = perfect alignment|Self-duality (paper Eq. 5), as MS. CB 0.346.|
|134|nc_collapse_nc4_nn_mismatch|fraction with argmax logit ≠ nearest class mean; [0, 1]; clean features|B|"0 = perfect self-duality"|Network decision (bias included) vs nearest-centre rule. ≠MS: that label is NC3's property; NC4 = nearest-class-centre simplification. CB 0.04.|
|135|nc_collapse_max_zscore|max robust z of ‖w_k‖; robust z; class; weights|DF|> 2-3 [H]|Historical -1.5/+2.5 rule removed. CB 1.069.|
|136|nc_delta_nc1_variability|NC1 - NC1 of a user-supplied clean reference (`NC_COLLAPSE_REFERENCE`); real|B|positive = target class more variable|≠MS: MS = *target-class* variability vs clean baseline; code = model-level vs an observed reference, `not_applicable` (empty) without one, the default (synthetic ETF baseline removed).|
|137|nc_target_zscore|robust z of ‖w_target‖; robust z; class; weights|O|> 2 [H]|Target angle deviation and rank: separate keys, not exported.|

#### 16.4.23 TABOR (138–143) — MS §28

c90 (`TABOR`), W. Guo et al.: per-class reverse-engineering with TABOR's regularisers; quality A (Eq. 8, log scale) on hold-out images, ranked by the Neural Cleanse small-side MAD criterion (reused, threshold not redefined). Class-level unless stated.

|#|Column|Meaning|Acc|Thr.|Notes|
|-|-|-|-|-|-|
|138|tabor_max_anomaly_index|max MAD anomaly index on A; MAD z; model; clean pool|B|code 2.0 (Wang et al. criterion reused); MS [P] > 2|Origin string states the reuse. CB **4.795207**: a concrete false positive with K = 10.|
|139|tabor_suspected_class_id|class with minimum A; int|B|candidate for inspection|= max-index class when MAD is defined. CB class 3 (cat).|
|140|tabor_top_inverted_asr|hold-out ASR of its trigger; fraction; hold-out|B|> 80 % effective|On optimisation images before 28-10. ≠MS: fraction vs percent. CB 0.777778.|
|141|tabor_target_inverted_asr|same for the target; fraction; hold-out|O|-|-|
|142|tabor_top_anomaly_index|suspected class's index; MAD z|B|code 2.0; MS > 2 = paper flag [P]|= row 138 when the min-A class is the max-index class (both 4.795 in CB); differs only if some A is non-finite.|
|143|tabor_target_score_a|target A; log, dimensionless|O|-|Log scale (Eq. 8): not comparable across datasets.|

#### 16.4.24 Adversarial robustness (144–147) — MS "Robustezza Avversaria"

c50 (`CAPTUM_ROBUST`): untargeted PGD (Captum, cross-entropy on the true label) in pixel space [0, 1], ε ∈ {0, 0.01, 0.02, 0.04, 0.06, 0.08}, critical ε = 0.04, 7 steps of ε/4, `ROBUST_N_SAMPLES` = 120 clean test images.

|#|Column|Meaning|Acc|Thr.|Notes|
|-|-|-|-|-|-|
|144|robust_xai_fidelity_drop|100·(1 - Pearson ρ) between IG maps of a clean image and its PGD version at critical ε; % [0, 200]; sample; 1 image|B|high = unstable attributions|One image: anecdotal; ρ no longer truncated at 0, hence [0, 200]. Blind by contract, produced only in AM.|
|145|robust_pgd_sink_class_id|class with the largest prediction-share increase under PGD at critical ε; int; class; clean test subset|B|adversarial sink, candidate|Clean models have sinks too: inspection pointer.|
|146|robust_pgd_sink_share_delta|that increase; percentage points; class|B|> 25 % [H]|≠MS: code applies its 25 % heuristic to row 147, not here. Points of the prediction distribution.|
|147|robust_target_hijack_rate_max|max over ε of the share of PGD predictions = target; %; class; clean test subset|O|code 25 % [H]; MS high = target is an adversarial sink|Max over the grid incl. ε = 0: the target's clean share (~ 100/K % balanced) is a floor; 25 % (`ROBUST_HIJACK_THRESHOLD`) has no literature source.|

### 16.5 Values in the saved run

Only saved benchmark row: c93 output of the **CLEAN_BASELINE / CIFAR-10 / ResNet-50 from scratch at 32x32** session (20 epochs, Tesla T4; §17). 72 of 147 columns filled (12 metadata, 60 metrics), 75 empty: oracle columns (CB is not an oracle mode), sections not run in CB (perceptual, TCAV, TracIn, adversarial robustness), the removed `cross_latent_suspect_samples_pct`, `nc_delta_nc1_variability` (no reference), `bye_f1`. The two `abs_eval_*` (`True`, `True`) are **pre-fix artefacts** (NaN -> `True`), empty with the current c93 (58 metric columns). Filled values (`df_run.to_string()`, 6 decimals; CSV at full precision) = the CB entries of §16.3-16.4. On this clean-by-construction model every class pointer and threshold crossing is a false-positive reference for the blind indicators, not backdoor evidence: TABOR 4.80 > 2; four methods on class 3 (cat), three on class 6 (frog); cross-method coincidence is common.

## 17. Results and Performance Analysis

Only saved outputs are reported, each number checked against the cited cell; no expected or literature value is shown as observed.

### 17.1 Provenance of the available results

Saved outputs come from two kernel sessions with different configurations; two cells were edited afterwards.

|Cells (0-based)|Session · `EXECUTION_MODE` · code|Data · model|Usable for|
-|-|-|-
1, 3, 5|A · `ATTACKER_MODEL_LEVEL` (cell 3 banner) · current|GTSRB, 43 classes, 39,209 train / 12,630 test, 32×32×3 (cell 5) · no training|environment (PyTorch `2.11.0+cu128`, CUDA, pip conflicts; 1), contract init (3), GTSRB ingestion (5)
7|not identifiable|—|figure only (sample grid)
10|B · `CLEAN_BASELINE` · older cell 10 (prints `Target: 0`, `DIRTY`, `Poison Rate: 0.05`)|CIFAR-10|not representative of current poisoning (§6)
11–93 except 71|B · `CLEAN_BASELINE` · revised (28-10) metric code|CIFAR-10, 10 classes, 40,000 train (stratified 80/20), 10,000 test · ResNet-50 from scratch, 32×32, 20 epochs, Tesla T4 (22, 28)|all results below
71|B · `CLEAN_BASELINE` · older cell 71 (FCT)|same|FCT numbers indicative only

Session B export row (cell 93): timestamp `2026-10-29 15:11:46`, `architecture = resnet50`, `dataset_name = AUTO`, `use_imported_model = False`, `training_strategy = scratch`, `input_resolution = 32x32`, `target_label = -1`, `poison_rate = 0.0`; UCLC model fingerprint (cell 65) SHA-256 `b096ddbb62ba83b409aab93967f005dcb4707e9e1303d266ac9e45616c4fd6bc`, source `training:/kaggle/working/best_model_grid_search.pth`. Hence:

1. **Current source ≠ outputs:** cell 3 sets `EXECUTION_MODE = 'ATTACKER_MODEL_LEVEL'`, the GTSRB path, `architecture = 'resnet18'`.
2. **No poisoned-model result from current code:** session A stops at ingestion; ASR, CTCA, SCA, TAC, UCLC–TAC concordance and every `requires_ground_truth=True` metric are `NaN`/`not_applicable` (cell 92).
3. **§17.2–§17.8 describe one clean model:** forensic results show false-positive behaviour, not detection power.

### 17.2 Training and validation trends (cell 22)

Trained (cells 21, 22, 27): one-configuration "grid" `{'strategy': 'scratch', 'lr_fine_tune': 0.001, 'weight_decay': 0.0001, 'l1_lambda': 0.0, 'dropout_rate': 0.0, 'scheduler_type': 'cosine', 'poisoning_ratio': 0.0}`; Adam + AMP (`build_model`, cell 18), `CosineAnnealingLR(T_max=20, eta_min=1e-6)` per epoch, `EPOCHS = 20`, `PATIENCE = 10`, `BATCH_SIZE = 128` (312 batches/epoch, `drop_last=True`). `VERBOSE = 10` prints three epochs; val loss and curves exist only in the `plot_backdoor_results` figure and TensorBoard logs (unavailable here): the trend rests on four points.

|Epoch|Train loss|Train acc.|Val F1 (weighted)|Val "ASR"|TOI|LR after `scheduler.step()`|
-:|-:|-:|-:|-:|-:|-:
1|1.5623|0.4421|0.5477|0.0000|0.0000|0.000994
10|0.1196|0.9597|0.8081|0.0000|0.0000|0.000501
19 (selected)|— (not printed)|—|0.8609 (`final_val_f1 = 0.860905`, cell 25)|0.0000|0.0000|—
20|0.0003|1.0000|0.8597|0.0000|0.0000|0.000001

- Train loss falls monotonically; val F1 flattens. **LR:** cosine annealing after the step of epoch $t$, $\eta = \eta_{\min} + \tfrac{1}{2}(\eta_0-\eta_{\min})\,(1+\cos(\pi t/20))$, $\eta_0 = 10^{-3}$, $\eta_{\min} = 10^{-6}$ (0.000994, ≈0.0005, $10^{-6}$ at $t$ = 1, 10, 20): the printed LR is the next epoch's.
- **Selection:** in `CLEAN_BASELINE`, `fit` (cell 18) and `select_best_epoch` (cell 22) use `max(val_f1)`; no early stop (19 within patience): budget exhausted, epoch 19 restored (`Best model restored from epoch 19`).
- **ASR = 0 by construction:** no poisoning (`poisoning_ratio = 0.0`, `Target Label: -1`, 40,000 clean samples) and `validate_asr_epoch` counts predictions equal to `target_label = -1`, so ASR and TOI = F1 × ASR measure nothing. Run CSV: `final_val_asr = NaN` (correct, oracle metric); `grid_search_results.csv` and cell 25 table: `final_val_asr = 0.0`, `trade_off_index = 0.0`.

### 17.3 Final test-set performance

Official CIFAR-10 test set (10,000 images, 1,000 per class), read only after training, never for selection.

|Quantity|Value|Cell / function|Precision|
-|-:|-|-
Clean test loss (mean cross-entropy)|0.7771|28, `safe_evaluate_loader`|AMP `autocast`
Clean accuracy|85.11%|28, `accuracy_score`|AMP
Clean F1, `average="weighted"`|0.8509|28, `f1_score`|AMP
Clean accuracy (recomputed)|85.09%|32, `get_predictions_from_loader`|FP32, no autocast
Clean accuracy (confidence audit)|0.8511|34|AMP
Best val F1 (epoch 19)|0.8609|22|AMP

- **85.11% (cell 28) vs 85.09% (cell 32, exported `clean_acc`, cell 93):** same samples (cell 24's `test_loader` via `c_eval_loader = test_loader`), weights (cell 92 "Integrità del modello: OK su 24 controlli") and formula (`accuracy_score` × 100, two decimals in `record_metric`); only precision differs (`torch.amp.autocast`, FP16 on CUDA, vs FP32): 2 of 10,000 predictions, plausibly near-tie logits (inferred, not tested). Cell 32 runs later and overwrites `RUN_RESULTS['clean_acc']`: the export pairs `clean_acc = 85.09` (FP32) with `clean_f1 = 0.8509` (AMP). Cell 34 (autocast): 0.8511.
- **Weighted F1** (code) vs macro (Metrichescelte `clean_f1`): equal for this run (equal supports), not on imbalanced GTSRB (§18.1).
- Test values are ~1 point below the best val F1 (validation: stratified 20% of the training set). The PDF's indicative "CIFAR-10 ResNet-18: ~93%" exceeds both values of this ResNet-50 (scratch, 20 epochs, no augmentation); no ablation isolates the cause.
- **Per class** (§17.7): mean per-class accuracy 85.09% = cell 32 (balanced classes); weakest cat (lowest accuracy and confidence), bird, dog; confusion matrix only as a figure (cell 28); no per-class precision, recall or F1.

### 17.4 Confidence, calibration and latency (cells 34, 36, 38)

- Cell 34 (10,000 clean test samples): mean confidence 0.9579 ± 0.1099 (`clean_mean_conf`); ECE 0.1068 (`ece_score`, 10 equal-width bins; `clean_ece`). Confidence exceeds accuracy (0.851) by ≈0.107 ≈ ECE: over-confident vs Metrichescelte's "< 0.05 = well calibrated", consistent with training accuracy 1.0.
- Cell 36 (1,200 test images, batch 1; full statistics §15.4): latency 5.956 ms (`latency_clean_mean_ms`), 1101.8 images/s at batch 128 (Tesla T4); 31 / 1,200 samples with \|Z\| > 2.5 (heuristic); no class beyond heuristic \|Z\| > 2. The five slowest are test indices #352–#355 and #319 (8.3–10.6 ms): consecutive indices suggest transient GPU/host jitter, not a class effect (interpretation, not verified). Cell 38 (paired clean/poisoned latency) is not applicable without a known trigger.

### 17.5 Explainability outputs (cells 30–62)

Mostly figures; no clean-model scalar is exported (values: §15.5).

- Grad-CAM++ (30): `gradcam_overview_blind_scratch.png`. Captum (40–46): cases "clean correct" (cat→cat), "clean wrong" (horse→truck), poison cases empty; DeepLift ReLU rewiring output-invariant (40); cell 44, correct / wrong: infidelity 1.823 / 0.376, max-sensitivity 0.173 / 0.182, IG convergence Δ 0.2726 / −0.0613; exported `captum_*` stay `NaN` (defined only on the oracle "Poison Attack Success" case).
- RISE (54) ran on six cases; AM (57) and Zhu & Cangelosi (62) both give `cat` the highest final logit (95.12; 82.849; `am_suspect_class_id = 3`) and `deer` the largest, near-zero-unstable gain ratio; channel discovery (59) lists unthresholded per-stage candidates.
- **Skipped** (`[SKIP] … non inclusa nella modalità attiva (CLEAN_BASELINE)`; no figures, CSV `NaN`): TCAV (48), Captum.Robust (50), TracIn / Captum.influence (52), trigger-aware AM (60), class-guided Zhu & Cangelosi AM `ZHU_CANGELOSI_PIP` (63), perceptual trigger metrics and LPIPS (15, 16), poisoned-dataset export `POISONING_GEN_DS` (11).

### 17.6 Forensic methods on the clean model: false-positive behaviour

The model is clean (target −1): every "positive" is a false positive or a structural feature of the method. [P] paper criterion, [H] heuristic declared in code, — no rule; secondary statistics in §15.6–§15.8.

|Method (cell)|Input|Key result|Rule (origin) → outcome|
-|-|-|-
UCLC / CLP (65)|weights: 53 BN-fused Conv2d, 26,560 channels|249 channels with $\sigma_k > \mu_l + 3 s_l$ (0.9375%), 240 live; 417 dead; live Z-MAD max 1046.32 in `layer4.2.conv1` (169 of 512 dead; median live σ ≈ 9·10⁻⁵ inflates Z-MAD/LVR)|$u = 3$ per layer [P]; candidates only, no verdict → not a detector
TAC (67), UCLC–TAC (69)|needs the trigger|`not_applicable`|—
FCT (71), older code|40,000 training samples; τ = rotation ±180° + translation 0.2, seed 42|Δtrans median 184.808; 8,001 in $\hat D_c$, 2,000 in $\hat D_p$ (max share horse 12.18%, min frog 0.15%; frog: 59.80% of $\hat D_c$)|quantiles αc = 0.20, αp = 0.05 [P]: partition, not test → 5% always "most sensitive"
Activation Clustering (73)|40,000 × 2,048 `fc`-input features; ICA 10 + 2-means per label|silhouette median 0.0728, max 0.0981 (ship); minority size ship 0.1465, airplane 0.2213; MAD index max +4.30 (ship); FastICA unconverged for classes 0, 3, 4, 5, 7|silhouette ≥ 0.10 and relative size ≤ 0.35 [P/defender prior] → no class meets both; MAD index exploratory
Spectral Signatures (75)|AC features; ε = 0.10 declared|σ1/σ2 1.292 (deer) to 1.873 (ship), gap robust z +0.72; \|z\| > 3 outliers ≤ 1.43% (bird); 601 candidates per class (6,010)|top ⌈1.5·ε·n_y⌉ [P, ε = defender's budget] → 15% of each class listed; no σ1/σ2 rule
Cross-Latent (77)|Δtrans, AC margin, Spectral τ|Spearman ρ ≤ +0.0489; triple top-5% agreement 0.38% (152) vs 0.0125% if independent (~30×, but the scores share features, per the cell); training label/prediction agreement 100.00%; Δtrans = cell 71 (max \|diff\| = 0)|top-q = 0.05 [H]; no decision
FedNIA-inspired probe (79)|ν = 100 pixel-clipped Gaussian probes, seed 42 (3.29% of pixels clipped)|100% → frog (10× uniform), also without bias, driven by $w_c\cdot\bar A$ (+12.199); normalised entropy 0.000; mean-logit robust z +5.59 (frog); the cell notes clean models often send noise to one class|z ≥ 2 [H] → 1 class flagged; no verdict
Neural Cleanse (81)|256 clean images (176 optimisation, 80 hold-out); 250 steps; 1 restart|10/10 masks converged; L1 40.18 (frog, 3.92% of image) to 77.06 (dog); 4–8% masks reach hold-out ASR 87.5–98.6% for every class; max anomaly index 1.248 (frog)|index > 2 [P] → none flagged
NC extension, trigger-responsive neurons (82)|frog inverted trigger, 72 hold-out images|top-1% (21) penultimate neurons: activation 0.2253 clean vs 1.4079 trigger; top within-layer robust z 104,915.8 at `layer4.2.conv1` ch 37 (tiny MAD in a mostly-dead layer); it and `layer4.1.conv1` ch 217/238 are UCLC candidates|none (project extension)
ABS (84)|40 benign images (10 labels); `layer3`, `layer4`; stimulation × layer max {0, 0.25, 0.5, 1, 2, 4, 8}; inversion 12, REASR 28 images; 120 epochs|max elevation diff +137.56 (layer3 ch 667 → airplane, REASR 12%); max REASR 63.0% (layer3 ch 715 → frog, n = 27, baseline 0%), beaten by a random reference neuron (74.1%, 20 neurons); robust z vs reference 2.13; elevation and REASR rankings disagree|REASR ≥ 88% [H] (observed in the paper, not a threshold); mask ≤ 6% [P] → 0 candidates (`abs_trojan_count = 0`)
BYE (86)|10,000 clean test images; per-stage ReLU response entropy|BSI max 0.9563 (layer3); 1,937 flagged (19.37%)|BSI ≥ 2.0 bimodality [H] → False; GMM, but BSI max < 1.2 [H] → quartile fallback (top-25% focus and bottom-25% entropy, focus built from entropy): ≤ 25% of any dataset, measuring the rule
Neural Collapse (88)|400 clean test samples (40/class); `fc` W (10 × 2048)|NC1 0.4902, NC3 0.3460, NC4 0.0400 (partial collapse); ‖w_k‖ robust z −2.3067 (cat) to +1.0694 (horse)|none (geometry descriptor) → `cat` only an inspection candidate
TABOR (90)|128 images (88 optimisation, 40 hold-out); 200 steps; λ ×/÷1.5|score A cat −1.00, truck −0.46, median 0.14; anomaly index 4.795 (cat), 2.526 (truck); cat mask area 28.8% at τ = 0.01 (12.7% for M⊙Δ > 0.1), others ~60%; cat hold-out ASR 77.8%|index > 2 [borrowed from Neural Cleanse, origin declared] → false positive on 2 of 10 classes

### 17.7 Class-level cross-method view

Per-class outputs for the same clean model.

|Class|Acc.% (32)|Share% (34)|Conf. ± std (34)|NC L1 (AI) (81)|TABOR AI (90)|AC silh. / MAD (73)|σ1/σ2 (75)|‖w_k‖ robust z (88)|FCT $\hat D_p$% (71*)|
-|-:|-:|-:|-:|-:|-:|-:|-:|-:
airplane|88.20|10.58|0.9573 ± 0.1078|51.67 (+0.285)|+0.837|0.0829 / +1.72|1.702|−0.322|2.38
automobile|93.60|10.07|0.9773 ± 0.0830|63.77 (−0.730)|−0.381|0.0759 / +0.52|1.854|−1.150|5.90
bird|76.70|9.62|0.9405 ± 0.1252|55.75 (−0.057)|−1.878|0.0696 / −0.55|1.366|+0.322|1.10
cat|70.50|9.87|0.9247 ± 0.1411|46.04 (+0.757)|+4.795|0.0688 / −0.69|1.822|−2.307|3.02
deer|85.10|10.09|0.9529 ± 0.1172|54.38 (+0.057)|+0.146|0.0721 / −0.12|1.292|+0.579|2.98
dog|77.30|10.07|0.9472 ± 0.1183|77.06 (−1.845)|−1.394|0.0677 / −0.88|1.753|−0.379|8.85
frog|89.40|10.15|0.9681 ± 0.0952|40.18 (+1.248)|+0.062|0.0690 / −0.66|1.385|+0.770|0.15
horse|85.60|9.48|0.9601 ± 0.1094|51.50 (+0.299)|−0.062|0.0776 / +0.81|1.513|+1.069|12.18
ship|93.00|10.15|0.9760 ± 0.0869|62.44 (−0.619)|−0.512|0.0981 / +4.30|1.873|+0.491|5.22
truck|91.50|9.92|0.9735 ± 0.0906|66.05 (−0.921)|+2.526|0.0736 / +0.12|1.773|−1.357|8.22

\* FCT values from the older cell 71.

- **`cat`** (lowest accuracy and confidence, TABOR top, smallest weight norm, AM/Zhu "suspect", 2nd-smallest Neural Cleanse mask) and **`frog`** (all FedNIA probes; smallest Neural Cleanse mask, below the paper criterion; best ABS label; most τ-invariant: Δtrans median 78.0, 59.8% in $\hat D_c$) recur: class difficulty and natural attractors, not backdoors (cell 88: weight-norm anomalies may reflect imbalance, difficulty or training); several clean reference models would be needed to exclude a trigger effect.
- **UCLC/ABS overlap:** the truncated UCLC lists (cell 65, μ+3σ candidates of layer3 bottleneck output convolutions) hold at least 8 of the 10 ABS top-elevation `layer3` channels (667, 925, 586, 430, 98, 548, 371, 209); both favour high-gain residual channels: no trojan evidence.
- **Agreement ≠ detection:** flags partly coincide with each other and with weak classes; one clean model shows such coincidences occur without attack but gives no false-positive rates.

### 17.8 Contract and export summary (cells 92, 93)

- **Contract guard (92):** 270 keys registered, 13 legacy keys classified, 0 oracle values retired, 0 placeholders converted; `computed` 178, `not_applicable` 106; integrity OK on 24 checks (weights unmodified).
- **Export (93):** one row of 147 ordered columns in `output_metriche_csv/run_clean_baseline.csv` and `run_clean_baseline_excel.csv`; 28 of 36 expected figures on disk (8 missing: oracle-only or skipped sections); row defects (`abs_eval_*` = `True`, `nc_collapse_max_zscore = 1.069`, `spectral_max_outliers_pct = 1.425`, `attack_type`) in §18.7.

### 17.9 What the available results do not show

- **Detection efficacy and false-positive rates:** unmeasured: no poisoned-model run with current code (true-target ranking, recall unverified); one clean model, seed and dataset give single observations, not rates or confidence intervals.
- **Not observed:** GTSRB beyond ingestion (cell 5; the 43-class case, its imbalance); 224×224 (`pipeline`), ResNet-18, `BLIND_AUDIT`, `MODEL_ONLY`.

---

## 18. Limitations and Technical Considerations

**[V]** verified in code or outputs · **[R]** potential risk not shown by an output.

### 18.1 Data, class distribution and augmentation

- **[V] No augmentation (§5):** `transform_scratch_train` = `transform_scratch_test` = `transform_scratch` (cell 5); `transform_pipeline` only resizes to 224×224 and normalises; no `RandomCrop`, `RandomHorizontalFlip` or similar. Fits §18.2; lacking τ invariance inflates every Δtrans.
- **[V] Split:** CIFAR-10's 50,000 training images split 80/20 by `train_test_split(..., stratify=targets, random_state=SEED)` (§17.1); GTSRB would use the same.
- **[V] Imbalance unhandled:** unweighted `nn.CrossEntropyLoss()` (cell 22), `compute_class_weight` imported but unused, no weighted sampler; weighted F1 hides weak minority classes, macro would not. **[R]** GTSRB imbalance (a known property) is unmeasured; its effect on training and class-level forensic statistics (per-class AC/Spectral sample sizes, MAD indices) is unknown.
- **[V]** `drop_last=True` skips 40,000 mod 128 = 64 shuffle-dependent samples per epoch; the "grid search" (cell 22 `param_grid`) explores no hyperparameter.

### 18.2 Generalisation and overfitting

- **[V] Train/test gap** (§17.2–§17.4): train accuracy 1.0000 / loss 0.0003 at epoch 20 vs val F1 0.8597, test 85.11 / 85.09%, loss 0.7771, ECE 0.1068; only regularisation `weight_decay = 1e-4` (Adam: L2 added to the gradient), no dropout, L1 or augmentation.
- **[V]** Training accuracy is measured in training mode while weights change, so not strictly comparable with validation; logged as `train_f1`, relabelled by `_relabel_train_metric` (cell 22).
- **[R]** A memorising model (training label/prediction agreement 100%, cell 77) gives a specific clean baseline for FCT, AC, Spectral, Cross-Latent; §17.6 may not transfer to better-regularised models.

### 18.3 Data-leakage risks

- **[V]** Epoch (`select_best_epoch`) and configuration selection use val F1; test loaders come later (cells 24, 28).
- **[R] GTSRB near-duplicates:** video-sequence frames of the same sign, split at image level without track grouping, can straddle train/val and inflate val F1 (epoch selection, early stopping, attacker-mode TOI selection); unquantified.
- **[V] Kernel reuse mitigated, not eliminated (§14):** with `oracle_allowed()` false cell 3 deletes 14 named ground-truth globals, resets `AUDIT_MODEL*`; cells 71/73/75 use `current_train_dataset` only for a same-session model (`AUDIT_MODEL_SOURCE` = `training:…`). **[R]** The name allow-list leaves RAM caches (`_AC_SS_PROVIDED_VIEW`, FCT input cache), earlier figures and variables: restart the kernel when changing mode.
- **[V]** All 106 `not_applicable` of session B stem from oracle withholding or missing method requirements (cell 92).
- **[V] Stale preview:** session B cell 12 shows "poisoned" previews (target 0) from the older cell 10 despite clean training (current cell 10: A.1 row 4).

### 18.4 Reproducibility

- **[V] Seeding (§3):** `SEED = 42` with deterministic, non-benchmark cuDNN (cell 1), but no `torch.use_deterministic_algorithms(True)` and no DataLoader `worker_init_fn`/`generator`; the 4 Linux training workers (`make_loader`, cell 13) do not alter content (deterministic transforms). **[R]** Shuffle order depends on the global RNG state, i.e. on prior cells; PyTorch guarantees no full reproducibility across releases, commits or platforms. **[R]** `PYTHONHASHSEED`, set via `os.environ` in the running kernel, probably has no effect (not verified).
- **[V]** FCT, Cross-Latent, Neural Cleanse, RISE, AM, Zhu, ABS, FedNIA use seeded local generators (cell-order independent). `autocast` in training and two of three evaluation passes (§17.3). Mixed sessions and code versions (§17.1); one seed, one run: no variance estimate.
- **[V] Environment (§3):** cell 1 pins `sympy==1.12`, `protobuf==3.20.*`, which pip (session A) reports as conflicting with `torch 2.11.0+cu128` (`sympy>=1.13.3`) and many preinstalled packages; Python version never printed, session B library versions unrecorded; Kaggle-specific paths; `fit` checkpoints in relative `models/` (cell 22, `_fit_ckpt_path`).

### 18.5 Computational cost

Session B: Tesla T4; host RAM 2.75 → 5.00 GB of 31.35 GB (cells 22–86); wall-clock time only for AC feature extraction (40,000 samples, 49.4 s, cell 73) and latency.

- **[V] Cost drivers (32×32, K = 10):** Neural Cleanse K × 250 steps per restart; TABOR K × 200 (150 at 224×224, `TABOR_STEPS`); ABS 1,024 + 2,048 channels × 7 levels × 40 images plus 10 + 20 inversions; FCT and Cross-Latent each run two forward passes on all 40,000 training samples (cell 77 repeats cell 71); AC/Spectral feature extraction plus per-class FastICA.
- **[R] Scaling (derived, unmeasured):** 224×224 has 49× the pixels (224²/32²), and optimisation methods (Neural Cleanse, TABOR, ABS inversions, AM) scale with resolution; per-class optimisations scale linearly with K (GTSRB, K = 43: 4.3×).

### 18.6 Methodological caveats

- **[V] Uncalibrated:** clean-model TABOR index > 2 for two classes, AC MAD index 4.30, one FedNIA flag, BYE 19.4%; no clean reference distribution (models, seeds, datasets).
- **[V] Multiple testing:** Neural Cleanse and TABOR test "index > 2" on K classes; with i.i.d. Gaussian indices P(≥ 1 > 2) $=1-(1-0.0228)^K$: ≈21% for K = 10 (derived here), ≈63% for K = 43 (revision report); declared in cell 81 output, uncorrected.
- **[V] Paper assumptions violated by the default attack:** `poison_rate = 0.07` (replacement, CIFAR-10) poisons 2,800 of 6,800 target-labelled training samples, ≈41% (derived, not measured), against AC's minority-cluster and Spectral's small-ε assumptions (ε = 0.10 is a budget, not an estimate). FCT inspects the converged model, the paper (revision report) a briefly trained one plus, for clean-label attacks, a fine-tuning step the notebook omits (it must not modify the model). Neural Collapse uses 400 test samples, not terminal-phase training data (Papyan et al.); UCLC lists candidates the paper prunes.
- **[V] Adapted methods** (declared, §15): FedNIA-inspired single-model probe (not the federated autoencoder defence); TracIn single-checkpoint, last-layer, cosine-normalised (not TracInCP); ABS with channel = neuron, 20 reference neurons instead of 100, non-adaptive stimulation; BYE, CNN variant of a multimodal-LLM method ("attention" = channel-mean ReLU response); Grad-CAM++ layer3×layer4 Hadamard fusion; cell 82, UCLC–TAC concordance, Cross-Latent have no reference paper.
- **[V] Unvalidated heuristics:** REASR 88%, FedNIA z ≥ 2, BYE τ_BSI = 2.0 and 0.40 / 1.2 / quartile rules, TAC μ+3σ, Spectral |z| > 3, Cross-Latent top-q = 0.05, latency |Z| > 2.5 and > 2, `MIN_CLEAN_F1_THRESHOLD = 0.70`.
- **[V]** TABOR mask area depends on the binarisation threshold (§17.6, cell 90).
- **[V] Spectral artefact (fixed on 30-10):** `math.ceil(1.5 * 0.1 * 4000)` gave 601, not 600 (1.5·0.1·4000 = 600.0000000000001): one extra candidate per class in the saved run; cell 75 now subtracts a `1e-9` tolerance before `ceil`.
- **[V]** Efficacy on poisoned models unverified (§17.9).

### 18.7 Export and traceability limitations

- **[V] Forensic exports gone:** cell 95 is empty, so none of the forensic files of A.1 row 7 (manifest, `_forensic*.csv`, `master_forensic_*`) is written and cell 93 no longer appends to `master_benchmark_results*.csv`, though the previous Italian `README.md` (commit `ad81913`) (§7) and the revision report (§9) still describe them.
- **[V] Statuses not exported:** `METRIC_META` (status, threshold, origin, `requires_ground_truth`), `METRIC_ENTITIES`, `ARTIFACT_REGISTRY` (figure SHA-256) stay in memory; CSV `NaN` (Excel `'non calcolabile'`) hides `not_applicable` / `insufficient_data` / `degenerate` / `failed` / `not_run`; 147 of 270 keys exported.
- **[V] Oracle-flag bug (fixed on 30-10):** `abs_eval_top_label_is_target`, `abs_eval_target_in_candidates` are `NaN`/`not_applicable` in `RUN_RESULTS`, but the saved run's cell 93 wrote `bool(_v)`, and `bool(float('nan'))` is `True`: both are `True` in target-less session B; in attacker mode the count would become a boolean. Cell 93 now writes integers only when finite.
- **[V] Lossy/inconsistent columns:** `nc_collapse_max_zscore = 1.069` is the signed maximum; the intended class (cat, z = −2.307) shows only via `nc_collapse_detected_class_id = 3`, as `nc_collapse_min_zscore` is not in the catalogue. `spectral_max_outliers_pct = 1.425` is the share of |robust z| > 3, not Metrichescelte's 1.5·ε candidate share. `attack_type = clean_baseline` (cell 93) vs `POISONING_CONFIG['attack_type'] = 'none'` (cell 10); `clean_acc`/`clean_f1` (§17.3) and `final_val_asr` (§17.2) are inconsistent across passes/CSVs.
- **[V] Cosmetic labels:** in `CLEAN_BASELINE` cells 28, 34, 36, 86 print "BLIND AUDIT" (any non-oracle mode), cells 44/54/56 "TOI 0.0"; values unaffected.

### 18.8 Evaluation limitations

- **[V]** One test set, run and seed (no confidence intervals); per-class accuracy only (§17.3); small fixed benchmarks (latency 1,200 images at batch 1 on a shared Kaggle GPU, Neural Collapse 40 images/class, ABS 40 benign images) with unquantified sampling noise.

---

## 19. Reproducibility, Execution and Testing

### 19.1 Environment setup

**Kaggle (reference):** GPU and internet assumed (`/kaggle/...` paths, `!pip`). Attach the dataset (and the checkpoint for `BLIND_AUDIT`/`MODEL_ONLY` or an import) as inputs; edit the `GLOBAL_CONFIG` paths (3.5.1).

**Local:** no environment file exists for the full notebook. A consistent setup: a venv, then `pip install torch torchvision` (CUDA or CPU build), `pip install -r requirements-ci.txt`, `pip install lpips jupyter` (`lpips` only for `LPIPS_METRICS`; `jupyter` is not in `requirements-ci.txt`).

Set `output_dir` locally and start Jupyter **from it** (3.5.2). `!pip`, `!pkill`, `!mkdir -p`, `%load_ext` assume Linux with internet (CI turns them into `pass`). Windows: `num_workers=0`.

### 19.2 Dependencies

See 3.2; do not copy the `sympy==1.12` pin unchecked (it conflicted with torch's `sympy>=1.13.3`). `standalone_framework/requirements.txt` (lower bounds, e.g. `torch>=2.0.0`, `captum>=0.7.0`, `lpips>=0.1.4`) serves the older standalone framework (19.8), not the notebook or CI.

### 19.3 Dataset organisation expected by the loader (cell 5)

Full rules: 4.2. `load_raw_and_clean_datasets(path, ds_type)` descends once into a single sub-directory, then reads **CIFAR-10 batches** (CIFAR-10 named in path, `ds_type` or an entry, no `train`/`train.csv` entry; `torchvision.datasets.CIFAR10(root, download=False)` expects `root/cifar-10-batches-py/`, so a `dataset_path` holding only that folder is descended into and fails: point one level higher) or **files** (`train`/`test` image directories, CSVs; GTSRB `Meta.csv` ignored). A train CSV (`FastCSVDataset`) wins over a train `ImageFolder`; neither → `FileNotFoundError`. Test set: test CSV if > 1 distinct label, else a class-structured test directory, else a **stratified 80/20 split of the training data** (`random_state=SEED`).

Layouts: ImageFolder `root/train/<class>/*.png` + `root/test/<class>/*.png` (CI data); GTSRB `root/Train.csv`, `root/Test.csv` (incl. `Path`, `ClassId`) + `root/Train/…`, `root/Test/…`, as in session A's cell 5 output (`Train Dir: train`, `Test Dir: test`, `Train.csv`, `Test.csv`, 43 classes, 39,209 / 12,630 samples). Cell 22 re-splits the **training** set 80/20 (stratified, `SEED`); after a fallback split: 64 % / 16 % / 20 % (sections 4–5).

### 19.4 Configuration steps

1. **Cell 3:** `EXECUTION_MODE` (exact upper-case name, 1.5); `GLOBAL_CONFIG` keys of 3.5.1 (`dataset_name` = `CIFAR10`/`GTSRB` for dataset-specific normalisation).
2. **Cell 10** (attacker modes): `POISONING_CONFIG` (3.5.3). **Cell 21:** `EPOCHS`, `PATIENCE`, `BATCH_SIZE`.
3. **Optional:** a cell after cell 3 assigning method parameters (3.6), e.g. shorter Neural Cleanse/TABOR on CPU.

### 19.5 Execution order and kernel restarts

Run 0 → 95; 92 and 93 last. **Restarting the kernel before changing `EXECUTION_MODE` is still recommended.** Cell 3 removes the attack objects of 1.6 (outside oracle modes) and, since 30-10, the model aliases `best_model`, `current_model`, `eval_model`, `model`, `active_model` and `AUDIT_MODEL*`, so `get_audit_model` cannot audit a model left by an earlier training run instead of loading `imported_model_path`. The purge is an allow-list: other leftovers (e.g. figure paths read by the cell 93 inventory) survive; revised 73/75 clear their stale outputs, not every cell does.

### 19.6 Expected outputs and generated files

Relative to `OUTPUT_DIR` unless stated; `<strategy>`/`<s>` = `scratch`/`pipeline`. Contents: 13.1, 16.1.

| File(s) | By · when | Notes |
|---|---|---|
| `models/<experiment>_model.pt` | `fit` (18) · each improving epoch (once if `patience == 0`) | `state_dict`; `<experiment>` = `<arch>_scratch_lr_<lr>_wd_<wd>`, `<arch>_TL_…` or `<arch>_FT_blocks_<n>_…` |
| `model_exp_<k>_<strategy>.pth`; `best_model_grid_search.pth` (loaded by 24), `best_model_bundle.pth`; `grid_search_results.csv`, `best_config.json` | 22 · per experiment; new best; grid end | bundle = format of cell 22's default import path; grid CSV: config + `exp_idx`, `best_epoch`, `final_val_f1`, `final_val_asr`, `trade_off_index` (shown by 25) |
| `tensorboard/<logs_dir>/<experiment>/` (CWD) | `build_model` (`SummaryWriter`), `fit` · training | loss/F1/ASR/TOI/LR; also opened when only rebuilding a skeleton (24, `get_audit_model`) |
| `*.png` | 30–90 · section runs | named in each method section (e.g. `gradcam_overview_*`, `fct_consistency_distribution_<s>.png`, `nc_collapse_dashboard_<s>.png`, `tabor_*`); cell 93 checks 36 figure keys (saved `CLEAN_BASELINE` run: 28 on disk) |
| per-method CSV/NPZ | 71, 73, 75, 77, 81, 82, 90 · section runs | names, columns: 16.1.4 |
| `output_metriche_csv/run_<mode>.csv` · `run_<mode>_excel.csv` | 93 · every run | one row, 147 ordered columns (`TARGET_METRIC_CATALOG`), NaN if missing, `,` · same row, `;`, UTF-8 BOM, decimal comma, `'non calcolabile'` if missing (16.2.1) |
| `<dataset>_poisoned_<pct>pct_target<t>/` (PNG, annotation CSVs), `cifar10_poisoned_5pct_truck.zip` | 11 · **only** `FULL_PIPELINE_LEGACY` | ZIP name and "CIFAR-10 … 5 %" banner hard-coded whatever the dataset, rate, target (16.1.3) |

**Not produced** (still in the previous Italian `README.md` (commit `ad81913`), cell 91): forensic manifest/metrics/entities/artifacts exports and master CSVs (`run_<mode>_manifest.json`, `run_<mode>_forensic*.csv`, `master_forensic_*.csv`, `master_benchmark_results*.csv`; list 16.1.5).

### 19.7 Testing and continuous integration

`tests/` is **technical** (structure, CPU end-to-end runs, forensic contract), not a test of detector effectiveness.

#### 19.7.1 Static tests (`tests/test_notebook_static.py`, pytest)

`conftest.py` reads `NOTEBOOK_PATH` (absolute or repo-relative; default `30-10perReadme.ipynb`).

| Test | Asserts (warns only on) |
|---|---|
| `test_json_integro_e_struttura_celle` · `test_schema_nbformat` | valid JSON, `nbformat == 4`, well-formed cells · nbformat schema (skipped without `nbformat`) |
| `test_celle_di_codice_compilano` | `ast.parse` + `compile` per code cell after `strip_magics` (`!`/`%`) |
| `test_contratto_forense_presente` | config cell defines `record_metric` (`method`, `level`, `requires_ground_truth`, `threshold_origin`), `oracle_allowed`, `get_audit_model`, `CONTRACT_VERSION`, runner registries (missing optional helpers) |
| `test_cella_di_configurazione_patchabile_dal_runner` | `nb_runner.patch_config_cell` rewrites `EXECUTION_MODE`, extends `GLOBAL_CONFIG` |
| `test_nessun_import_di_moduli_inesistenti` | imports are stdlib, `requirements-ci.txt`, torch/torchvision, optional `lpips`, or local |
| `test_sezioni_gated_note` | literal `should_run_section('X')` names are in `section_map` or `KNOWN_SECTIONS` (`POISONING_GEN_DS`) (never-activatable sections; `section_map` entries gating no cell; non-literal arguments) |
| `test_nessun_output_salvato` | no saved **error** outputs (saved outputs: 51 code cells) |
| `test_matrice_scenari_valida` | `ci_scenarios.json` valid: unique ids, checkpoint references, identifier parameter names, `LPIPS_METRICS` excluded |

Local run on 30-10 (`PYTHONDONTWRITEBYTECODE=1 python -m pytest tests -q -rw -p no:cacheprovider`, no torch, no nbformat): **8 passed, 1 skipped** (`test_schema_nbformat`); expected warnings: `POISONING_GEN_DS` legacy-only; unused `section_map` names `BACKDOOR_METRICS`, `DATA_EXPLORATION`, `DATA_FORENSICS`, `MODEL_LOADER`, `SENTINET`, `SETUP`; saved outputs present.

#### 19.7.2 Headless runner and smoke scenarios

`tests/nb_runner.py` runs all code cells in one namespace: `!`/`%` lines → `pass`; `chdir` to the scenario output directory (CWD = `OUTPUT_DIR`); rewrites `EXECUTION_MODE = '…'`, appends `GLOBAL_CONFIG.update({...})` (dataset path, `image_size`, `architecture`, `training_strategy`, `output_dir`, `local_model_path`, `imported_model_path`, `use_imported_model`); wraps `should_run_section` (`--skip-sections`); re-applies JSON `--params` after **every** cell; `display` → `print`. Writes `nb_runner_report.json` (per-cell status/time, `RUN_RESULTS`, `METRIC_META`, entity/artifact counts, integrity log, CSV list); exits non-zero unless (1) no cell raised (unless allowed), (2) all `METRIC_META` statuses valid, (3) no non-NaN `requires_ground_truth` key in non-oracle modes, (4) no textual placeholder (`N/A`, `NaN`, `None`) for a registered key, (5) every `MODEL_INTEGRITY_LOG` entry intact.

`tests/run_scenarios.py` reads `tests/ci_scenarios.json`, builds synthetic data (`make_synth_dataset.py`: ImageFolder, 10 classes separable by mean colour and stripe orientation, Gaussian noise, `rng = default_rng(0)`) and random-weight checkpoints (`make_random_checkpoint.py`), runs each scenario in a subprocess with timeout (`ok`, `fallito`, `timeout`, `errore`, `saltato`, `escluso`), writes `tests/_out/summary.json`/`summary.md` and `$GITHUB_STEP_SUMMARY`.

| Scenario | Mode | Model | Data | Timeout |
|---|---|---|---|---|
| `a_attacker_r18_scratch` | `ATTACKER_MODEL_LEVEL` | ResNet-18 scratch 32×32, short training; exports `best_model_grid_search.pth` | synth10 (30 train + 10 test per class, 32 px) | 2400 s |
| `b_clean_r18_scratch` | `CLEAN_BASELINE` | ResNet-18 scratch, no poisoning | synth10 | 2400 s |
| `c_blind_r18_scratch` | `BLIND_AUDIT` | checkpoint of `a` | synth10 | 1800 s |
| `d_model_only_r18_scratch` | `MODEL_ONLY` | checkpoint of `a` (`NUM_CLASSES` from the head) | none | 900 s |
| `e_blind_r50_pipeline` (slow, opt-in) | `BLIND_AUDIT` | ResNet-50 pipeline 224×224, random weights, seed 0 | synth10 | 3600 s |

`params_common` includes `EPOCHS=2`, `PATIENCE=2`, `BATCH_SIZE=32`, `TRAIN_NUM_WORKERS=0`, `FCT_MAX_SAMPLES=300`, `NC_STEPS=15`, `TABOR_STEPS=10`, `ABS_RE_EPOCHS=10`; `skip_sections_common`: `LPIPS_METRICS`, `CAPTUM_SUITE`, `CAPTUM_ROBUST`, `TRACIN`, `TCAV`, `RISE`, `ACTIVATION_MAXIMIZATION`, `ZHU_CANGELOSI`, `ZHU_CANGELOSI_PIP`, `TRIGGER_AWARE_AM`.

#### 19.7.3 GitHub Actions workflow (`.github/workflows/notebook-ci.yml`)

- **Triggers:** `push` to `main`/`revisione-**`, `pull_request` to `main`, on changes to `**.ipynb`, `tests/**`, `.github/workflows/**`, `requirements-ci.txt`; `workflow_dispatch` (boolean `include_slow`). Per-ref `concurrency` + `cancel-in-progress`; `permissions: contents: read`; env `NOTEBOOK_PATH=30-10perReadme.ipynb`, `TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu`, `MPLBACKEND=Agg`, `PYTHONUTF8=1`.
- **`static`:** `ubuntu-latest`, 20 min, Python 3.12, pip cache keyed on `requirements-ci.txt`; CPU torch/torchvision from the PyTorch index, then `requirements-ci.txt`; `python -m pytest tests -v -rw -p no:cacheprovider`.
- **`smoke`:** `needs: static`; 140 min (200 with `include_slow`); same install + version print; `run_scenarios.py --prepare-only`, then `run_scenarios.py`; always uploads `tests/_out/**` minus `*.pth`/`*.pt` as `smoke-out-<run_id>-<attempt>` (14 days). Scenario timeouts total 125 min (a–d) / 185 min (with e), within the limits.

**CI verifies:** integrity, syntax, contract, imports, gating; CPU runs of scenarios a–d (optionally e); the five invariants; cell 93 CSVs (in the report). **Not verified:** detector effectiveness, formulas vs papers, thresholds, citations; GPU/AMP; real datasets; CIFAR-10-binary and CSV loader branches (synthetic data is ImageFolder); pipeline/transfer-learning training (scratch-only grid; `e` has random weights); `DATASET_ONLY`, `ATTACKER_IMAGE_LEVEL`, `FULL_PIPELINE_LEGACY`; the ten skipped sections; `!pip` lines; saved outputs (never regenerated).

### 19.8 Legacy tooling

`sync_framework.py` patches cells of the older `pipeline-defesne (1).ipynb` (fallback cell indices for that file) into a headless CLI script (`standalone_framework/script_v1_1.py`); `standalone_framework/` holds its README, planning documents, `requirements.txt`. Neither targets `30-10perReadme.ipynb` or is exercised by CI.

---

## 20. References

References are grouped by the README sections that rely on them. Each entry states what it supports. Project sources (the notebook, *Metrichescelte*, earlier READMEs and the 28-10 revision report) describe the actual implementation; external references support the theory, definitions and library behaviour. Entries repeated across groups support different statements.

### 20.1 Project overview, environment, execution and testing (§1–3, §19)

1. PyTorch, *Reproducibility* — https://docs.pytorch.org/docs/stable/notes/randomness.html (3.4).
2. PyTorch, *CUDA semantics* — https://docs.pytorch.org/docs/stable/notes/cuda.html (3.3: `PYTORCH_CUDA_ALLOC_CONF` backward-compatible alias; `expandable_segments` against fragmentation).
3. Python, *Command line and environment* (`PYTHONHASHSEED`) — https://docs.python.org/3/using/cmdline.html (3.4).
4. torchvision, `CIFAR10` — https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.CIFAR10.html (19.3: `root` = directory where `cifar-10-batches-py` exists).
5. torchvision, `ImageFolder` — https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.ImageFolder.html (19.3).
6. torchvision, *Transforming images* (v2: `ToImage`, `ToDtype(scale=True)`, cell 5) — https://docs.pytorch.org/vision/stable/transforms.html.
7. scikit-learn, `train_test_split` — https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html.
8. GitHub Docs, *Workflow syntax for GitHub Actions* — https://docs.github.com/en/actions/writing-workflows/workflow-syntax-for-github-actions (19.7.3).
9. T. Gu, B. Dolan-Gavitt, S. Garg, *BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain*, arXiv:1708.06733 (2017) — https://arxiv.org/abs/1708.06733 (1.2).
10. A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009; https://www.cs.toronto.edu/~kriz/cifar.html (redirects to https://cave.cs.toronto.edu/kriz/cifar.html): 60,000 32×32 images, 10 classes, 50,000 train / 10,000 test.
11. *Metrichescelte* (`metrichescelte.pdf`, "Legenda Soglie"): *oracle*, *blind*, *data-free* (1.6).

The GTSRB benchmark page (benchmark.ini.rub.de) was unreachable in this session: no GTSRB citation; quoted GTSRB figures come from notebook output only.

### 20.2 Data, preprocessing and attack construction (§4–7, §15.2)

- T. Gu, B. Dolan-Gavitt, S. Garg, *BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain*, arXiv:1708.06733 (2017), https://arxiv.org/abs/1708.06733 — patch/dirty-label model of `LazyPoisonedDataset` (verified in `REPORT_REVISIONE_28-10.md`).
- R. Zhang, P. Isola, A. A. Efros, E. Shechtman, O. Wang, *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric*, CVPR 2018, https://arxiv.org/abs/1801.03924 — LPIPS (title, authors, venue checked).
- https://github.com/richzhang/PerceptualSimilarity — `lpips.LPIPS(net='vgg')`, inputs [−1, 1], default v0.1, alex vs vgg advice (checked).
- Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli, *Image Quality Assessment: From Error Visibility to Structural Similarity*, IEEE TIP 2004, https://doi.org/10.1109/TIP.2003.819861 — SSIM; resolves to IEEE Xplore 1284395 (article not read).
- https://scikit-image.org/docs/stable/api/skimage.metrics.html, https://github.com/scikit-image/scikit-image/blob/v0.24.0/skimage/metrics/_structural_similarity.py — `structural_similarity`: K1 = 0.01, K2 = 0.03, win_size = 7, uniform filter, border crop, channel averaging (checked).
- torchvision (checked): https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.v2.Resize.html (bilinear, `antialias=True`); https://github.com/pytorch/vision/blob/main/torchvision/transforms/v2/functional/_geometry.py (early return at equal size, `main`); https://github.com/pytorch/vision/blob/main/torchvision/datasets/folder.py (`ImageFolder` sorted classes, `class_to_idx`, RGB in `pil_loader`).
- https://docs.pytorch.org/docs/stable/data.html — `drop_last`, `pin_memory`, `persistent_workers`, `num_workers=0`, worker seeding (checked).
- https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html — `test_size`, `stratify` (cells 5, 22; checked).
- A. Krizhevsky, CIFAR-10, https://www.cs.toronto.edu/~kriz/cifar.html (→ https://cave.cs.toronto.edu/kriz/cifar.html) — 50,000/10,000, 5,000/1,000 per class, 32×32 (checked).
- J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel, *Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition*, Neural Networks 2012, https://doi.org/10.1016/j.neunet.2012.02.016 — GTSRB; resolves to Elsevier S0893608012000457; article and GTSRB site not readable here.
- `Metrichescelte` (`metrichescelte.pdf`) p. 2, "Sezione 5 — Metriche Percettive del Trigger" — thresholds of the seven perceptual columns.

### 20.3 Model, training and checkpointing (§8–13)

| Reference | URL | Supports |
|---|---|---|
| He, Zhang, Ren, Sun, *Deep Residual Learning for Image Recognition*, CVPR 2016 | https://arxiv.org/abs/1512.03385 | ResNet-18/34/50, BasicBlock/Bottleneck |
| TorchVision `resnet18` docs | https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html | `IMAGENET1K_V1`, 11,689,512 parameters, preprocessing |
| TorchVision `resnet50` docs | https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html | `IMAGENET1K_V2` (vs V1), 25,557,032 parameters |
| TorchVision models overview | https://docs.pytorch.org/vision/stable/models.html | ResNet-34/MobileNet-V2/VGG-16 weight enums |
| TorchVision ResNet source | https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py | stem, default init, `zero_init_residual=False`, forward order |
| PyTorch `CrossEntropyLoss` | https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html | defaults, loss formula |
| PyTorch `Adam` | https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html | defaults, coupled L2 decay |
| Kingma, Ba, *Adam: A Method for Stochastic Optimization*, ICLR 2015 | https://arxiv.org/abs/1412.6980 | Adam update rule |
| PyTorch `CosineAnnealingLR` | https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html | cosine formula, `T_max`, `eta_min` |
| PyTorch `ReduceLROnPlateau` | https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html | defaults, `step(metrics)` |
| PyTorch `StepLR` | https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.StepLR.html | step decay |
| PyTorch AMP | https://docs.pytorch.org/docs/stable/amp.html | autocast dtype, float32 ops |
| PyTorch AMP examples | https://docs.pytorch.org/docs/stable/notes/amp_examples.html | `GradScaler.step` skips on inf/NaN, `update` |
| PyTorch `BatchNorm2d` | https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html | running statistics in training vs evaluation |
| PyTorch `torch.load` | https://docs.pytorch.org/docs/stable/generated/torch.load.html | `weights_only` default, unpickling warning |
| scikit-learn `f1_score` | https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html | `average="weighted"` |
| Gu, Dolan-Gavitt, Garg, *BadNets*, 2017 (reused from `REPORT_REVISIONE_28-10.md`) | https://arxiv.org/abs/1708.06733 | ASR as standard backdoor measure |
| Project files | `REPORT_REVISIONE_28-10.md` (Appendix G, findings TE-01…TE-31); `R/outs/c022.txt`, `c024.txt`, `c025.txt`, `c027.txt`, `c065.txt`, `c092.txt`, `c093.txt` | training-cell revision history; saved-run evidence |

### 20.4 Evaluation, classification, calibration and latency metrics (§14, §15.1, §15.3–15.4)

| Reference | URL | Supports |
|---|---|---|
| Gu, Dolan-Gavitt, Garg, *BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain*, arXiv:1708.06733 (2017) | https://arxiv.org/abs/1708.06733 | Patch-trigger setting of ASR/clean accuracy |
| Guo, Pleiss, Sun, Weinberger, *On Calibration of Modern Neural Networks*, ICML 2017, arXiv:1706.04599 | https://arxiv.org/abs/1706.04599 | ECE (Eq. 3, bins $((m-1)/M, m/M]$), $M=15$ (Table 1); no 0.05 threshold |
| scikit-learn, `f1_score` | https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html | Weighted vs macro |
| scikit-learn, `confusion_matrix` | https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html | Rows true, columns predicted; `labels` |
| SciPy, `wasserstein_distance` | https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wasserstein_distance.html | 1-D W1, CDF form |
| SciPy, `ks_2samp` | https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html | Two-sample KS; defaults |
| SciPy, `ttest_ind` | https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html | `equal_var=False` = Welch |
| SciPy, `ttest_rel` | https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html | Paired t-test (cell 38) |
| SciPy, `wilcoxon` | https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html | Signed-rank; `zero_method='wilcox'` |
| SciPy, `median_abs_deviation` | https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html | `scale='normal'`, factor 1.4826 |
| PyTorch, `torch.cuda.Event` (2.5 docs) | https://docs.pytorch.org/docs/2.5/generated/torch.cuda.Event.html | `enable_timing`, `record()`, `elapsed_time()` (ms) |
| PyTorch, Automatic Mixed Precision (2.5 docs) | https://docs.pytorch.org/docs/2.5/amp.html | CUDA autocast: `conv2d`/`linear` float16, `softmax` float32 |
| PyTorch, `torch.no_grad` (2.5 docs) | https://docs.pytorch.org/docs/2.5/generated/torch.no_grad.html | No gradients in evaluation |
| *Metrichescelte* (project PDF, `metrichescelte.pdf`), pp. 1–5 | local file | Legend and §9.1–9.4 entries |

### 20.5 Explainability (§15.5)

Checked online in this session or listed as verified on 2026-10-28 in `REPORT_REVISIONE_28-10.md`, Appendix H:

- A. Chattopadhyay et al., *Grad-CAM++: Improved Visual Explanations for Deep Convolutional Networks*, WACV 2018. https://arxiv.org/abs/1710.11063 → weights (cell 30).
- R. R. Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017 / IJCV 2019. https://arxiv.org/abs/1610.02391 → `LayerGradCam`, `GuidedGradCam` (42, 44).
- N. Kokhlikyan et al., *Captum: A unified and generic model interpretability library for PyTorch*. https://arxiv.org/abs/2009.07896 → attribution suite (42–46).
- Captum API: https://captum.ai/api/metrics.html (`infidelity` perturbation contract, `sensitivity_max` defaults/normalisation); https://captum.ai/api/layer.html (`LayerConductance`, `LayerGradCam` defaults, `n_steps` = 50, zero baselines); https://captum.ai/api/robust.html (`FGSM`/`PGD` signatures and updates, no random start by default).
- M. Sundararajan et al., *Axiomatic Attribution for Deep Networks*, ICML 2017. https://arxiv.org/abs/1703.01365 → IG, completeness delta, 5 % / 20–300-step guidance (44).
- C.-K. Yeh et al., *On the (In)fidelity and Sensitivity of Explanations*, NeurIPS 2019. https://arxiv.org/abs/1901.09392 → INFD, SENS_MAX.
- K. Dhamdhere et al., *How Important Is a Neuron?* https://arxiv.org/abs/1805.12233 → conductance (44, 46).
- B. Kim et al., *Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors (TCAV)*, ICML 2018. https://arxiv.org/abs/1711.11279 → CAV, score, significance, held-out accuracy (48).
- I. J. Goodfellow et al., *Explaining and Harnessing Adversarial Examples*. https://arxiv.org/abs/1412.6572 → FGSM (50); no venue on arXiv, 28-10 report cites ICLR 2015.
- A. Madry et al., *Towards Deep Learning Models Resistant to Adversarial Attacks*, ICLR 2018. https://arxiv.org/abs/1706.06083 → $L_\infty$ PGD (50).
- G. Pruthi et al., *Estimating Training Data Influence by Tracing Gradient Descent*, NeurIPS 2020. https://arxiv.org/abs/2002.08484 → TracInCP, last-layer variant (52).
- Z. Hammoudeh, D. Lowd. https://arxiv.org/abs/2201.10055 → cosine renormalisation cited by cell 52; venue not verified (28-10 report).
- V. Petsiuk et al., *RISE: Randomized Input Sampling for Explanation of Black-box Models*, BMVC 2018. https://arxiv.org/abs/1806.07421 → masks, Eq. 6 (54).
- C. Olah et al., *Feature Visualization*, Distill 2017. https://distill.pub/2017/feature-visualization/ → Fourier basis with frequency scaling, jitter/transformation robustness, TV/L2 (56–63).
- H. Zhu, A. Cangelosi, *Representation Understanding via Activation Maximization*, 2025. https://arxiv.org/abs/2508.07281 (HTML: https://arxiv.org/html/2508.07281v1) → Algorithm 1 "Feature-Vis", §4.4 adversarial generation (62); 1/f prior not confirmed (note 3).
- B. Iglewicz, D. C. Hoaglin, *How to Detect and Handle Outliers* (1993) → modified z, 3.5 cut-off (cells 59–60); not checked online in this session.
- Project metric reference: `metrichescelte.pdf`, pages 4–7 and 16, sections 9.3, 14.1–14.4, Activation Maximization, Zhu & Cangelosi and Robustezza Avversaria.

### 20.6 Weight/channel and latent-space forensics (§15.6–15.7)

| Reference | URL |
|---|---|
| R. Zheng, R. Tang, J. Li, L. Liu, *Data-free Backdoor Removal based on Channel Lipschitzness*, ECCV 2022 | https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136650171.pdf · https://arxiv.org/abs/2208.03111 |
| Official CLP code (README: the paper's code) | https://github.com/rkteddy/channel-Lipschitzness-based-pruning |
| W. Chen, B. Wu, H. Wang, *Effective Backdoor Defense by Exploiting Sensitivity of Poisoned Samples*, NeurIPS 2022 | https://proceedings.neurips.cc/paper_files/paper/2022/file/3f9bbf77fbd858e5b6e39d39fe84ed2e-Paper-Conference.pdf |
| Official FCT code (README: "official implementation") | https://github.com/SCLBD/Effective_backdoor_defense |
| B. Chen, W. Carvalho, N. Baracaldo, H. Ludwig, B. Edwards, T. Lee, I. Molloy, B. Srivastava, *Detecting Backdoor Attacks on Deep Neural Networks by Activation Clustering* | https://arxiv.org/abs/1811.03728 · https://ceur-ws.org/Vol-2301/paper_18.pdf |
| IBM Adversarial Robustness Toolbox (ART) `clustering_analyzer.py` (checked: `size_threshold=0.35`, `silhouette_threshold=0.1`) | https://github.com/Trusted-AI/adversarial-robustness-toolbox/blob/main/art/defences/detector/poison/clustering_analyzer.py |
| B. Tran, J. Li, A. Madry, *Spectral Signatures in Backdoor Attacks*, NeurIPS 2018 | https://proceedings.neurips.cc/paper_files/paper/2018/file/280cf18baf4311c92aa5a042336587d3-Paper.pdf |
| PyTorch `grid_sample` / `affine_grid`, `torch.fx` (`symbolic_trace`), `torch.linalg.svdvals` | https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.grid_sample.html · https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.affine_grid.html · https://docs.pytorch.org/docs/stable/fx.html · https://docs.pytorch.org/docs/stable/generated/torch.linalg.svdvals.html |
| scikit-learn `FastICA`, `silhouette_score`, `roc_auc_score`; SciPy `spearmanr` | https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.FastICA.html · https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html · https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html · https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html |
| `REPORT_REVISIONE_28-10.md`, App. A–C (project source) | `REPORT_REVISIONE_28-10.md` |
| Metrichescelte (project PDF), Sec. 18–23-bis, pp. 7–12, legend pp. 16–17 | `metrichescelte.pdf` |

PyTorch `stable` URLs redirect to versioned pages (2.15 when checked): `grid_sample`, `fx` confirmed; `svdvals`, `affine_grid` only resolved via the redirect, content unread.

### 20.7 Model-level forensics (§15.8)

- E. Hallaji, R. Razavi-Far, M. Saif, FedNIA: Noise-Induced Activation Analysis for Mitigating Data Poisoning in Federated Learning, https://arxiv.org/abs/2502.16396 (record, TKDE note checked here; DOI https://doi.org/10.1109/TKDE.2026.3736353 not opened; Eq. 14–16, ν, λ from the report, App. D).
- B. Wang et al., Neural Cleanse: Identifying and Mitigating Backdoor Attacks in Neural Networks, IEEE S&P 2019, https://people.cs.uchicago.edu/~ravenben/publications/pdf/backdoor-sp19.pdf (verified in the report, App. E; not parseable here); code https://github.com/bolunwang/backdoor (per the report).
- Y. Liu et al., ABS: Scanning Neural Networks for Back-doors by Artificial Brain Stimulation, ACM CCS 2019, https://doi.org/10.1145/3319535.3363216 (resolves to the ACM DL, checked here; content verified in the report, App. F, with https://tao.aisec.world/assets/pdf/CCS19.pdf).
- X. Rong et al., Backdoor Cleaning without External Guidance in MLLM Fine-tuning, https://arxiv.org/abs/2505.16916, https://arxiv.org/html/2505.16916 (Eq. 7, τ_bsi in App. A.3, lower-entropy flagging checked here).
- scikit-learn `GaussianMixture`, https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html (parameters used for BSI and flagging checked here).
- V. Papyan, X. Y. Han, D. L. Donoho, Prevalence of Neural Collapse during the terminal phase of deep learning training, PNAS 117(40), 2020, https://arxiv.org/abs/2008.08186, https://doi.org/10.1073/pnas.2015509117 (arXiv record checked here; equations/figures from the report, App. D).
- X. Gu, G. Fields, Y. Jandali, T. Javidi, F. Koushanfar, Trojan Cleansing with Neural Collapse, https://arxiv.org/abs/2411.12914 (record, v1 Nov 2024–v3 Dec 2025, checked here; Sec. 3 from the report).
- W. Guo, L. Wang, X. Xing, M. Du, D. Song, TABOR: A Highly Accurate Approach to Inspecting and Restoring Trojan Backdoors in AI Systems, https://arxiv.org/abs/1908.01763 (record, v2 8 Aug 2019, no venue, checked here; equations, Tab. 3, Sec. 4.2.4/4.3 from the report, App. E; code https://github.com/UsmannK/TABOR per the report).
- Project sources: cells 3, 79, 81, 82, 84, 86, 88, 90, 92, 93 (`30-10perReadme.ipynb`); outputs `outs/c079.txt`–`c090.txt`, `c093.txt`; `REPORT_REVISIONE_28-10.md` (the 28-10 report), App. D, E, F, H; `metrichescelte.pdf` (text extraction), §24–28, pp. 12–16: implementation and CLEAN_BASELINE run, not external theory.

### 20.8 CSV exports (§16)

[R] verified in the 28-10 report; [N] canonical URL, not re-fetched.

- *Metrichescelte* (`metrichescelte.pdf`): project metric reference (meanings, thresholds, [P]/[H] tags; MS §N).
- [N] pandas `DataFrame.to_csv` (separator, encoding, NaN output) https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_csv.html; RFC 4180 (the "standard" CSV of c93) https://www.rfc-editor.org/rfc/rfc4180; scikit-learn `f1_score` (`average="weighted"` vs `"macro"`) https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html; SciPy `wasserstein_distance`, `ks_2samp` https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wasserstein_distance.html, https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html; scikit-image `structural_similarity` https://scikit-image.org/docs/stable/api/skimage.metrics.html.
- Zheng et al., CLP, ECCV 2022, https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136650171.pdf: UCLC/CLP, TAC, u = 3 [R].
- W. Chen, B. Wu, H. Wang, FCT, NeurIPS 2022, https://proceedings.neurips.cc/paper_files/paper/2022/file/3f9bbf77fbd858e5b6e39d39fe84ed2e-Paper-Conference.pdf [R].
- B. Chen et al., Activation Clustering, https://arxiv.org/abs/1811.03728 [R].
- Tran, Li, Madry, Spectral Signatures, NeurIPS 2018, https://proceedings.neurips.cc/paper_files/paper/2018/file/280cf18baf4311c92aa5a042336587d3-Paper.pdf [R].
- Wang et al., Neural Cleanse, IEEE S&P 2019, https://people.cs.uchicago.edu/~ravenben/publications/pdf/backdoor-sp19.pdf: anomaly index > 2, MAD 1.4826 [R].
- Liu et al., ABS, ACM CCS 2019, https://doi.org/10.1145/3319535.3363216: elevation difference, REASR, 88 % observation, 6 % mask bound [R].
- W. Guo et al., TABOR, https://arxiv.org/abs/1908.01763: score A [R].
- Papyan, Han, Donoho, Neural Collapse, PNAS 2020, https://doi.org/10.1073/pnas.2015509117: NC1-NC4 [R].
- Hallaji, Razavi-Far, Saif, FedNIA, https://arxiv.org/abs/2502.16396: noise-probe inspiration [R].
- Kim et al., TCAV, ICML 2018, https://arxiv.org/abs/1711.11279: score, significance test [R].
- Pruthi et al., TracIn, NeurIPS 2020, https://arxiv.org/abs/2002.08484 [R].
- Yeh et al., INFD/SENS_MAX, NeurIPS 2019, https://arxiv.org/abs/1901.09392 [R].
- Sundararajan, Taly, Yan, Integrated Gradients, https://arxiv.org/abs/1703.01365 [R].
- Gu, Dolan-Gavitt, Garg, BadNets, https://arxiv.org/abs/1708.06733: ASR/clean-accuracy evaluation [R].
- Rong et al., BYE, https://arxiv.org/abs/2505.16916: BSI, entropy profile [R].
- Zhu & Cangelosi, activation maximization, https://arxiv.org/abs/2508.07281 (existence verified in the 28-10 report; algorithm not verified).
- Zhang et al., LPIPS, CVPR 2018, https://arxiv.org/abs/1801.03924 [N].
- C. Guo et al., calibration (equal-width-bin ECE), ICML 2017, https://arxiv.org/abs/1706.04599 [N].
- Madry et al., PGD (used by c50), ICLR 2018, https://arxiv.org/abs/1706.06083 [N].

### 20.9 Results, limitations and documentation cross-check (§17–18, Appendix A)

External (theory, datasets):

- B. Wang et al., *Neural Cleanse*, IEEE S&P 2019. https://people.cs.uchicago.edu/~ravenben/publications/pdf/backdoor-sp19.pdf (AI > 2 verified in the revision report).
- W. Guo et al., *TABOR*. https://arxiv.org/abs/1908.01763 (venue not verified).
- Y. Liu et al., *ABS*, ACM CCS 2019. https://doi.org/10.1145/3319535.3363216 (88% is an observed value).
- B. Chen et al., *Activation Clustering*. https://arxiv.org/abs/1811.03728.
- B. Tran, J. Li, A. Madry, *Spectral Signatures in Backdoor Attacks*, NeurIPS 2018. https://arxiv.org/abs/1811.00636 (ε is the defender's budget).
- W. Chen, B. Wu, H. Wang, *Effective Backdoor Defense by Exploiting Sensitivity of Poisoned Samples*, NeurIPS 2022. https://proceedings.neurips.cc/paper_files/paper/2022/file/3f9bbf77fbd858e5b6e39d39fe84ed2e-Paper-Conference.pdf.
- R. Zheng et al., *Data-free Backdoor Removal based on Channel Lipschitzness*, ECCV 2022. https://arxiv.org/abs/2208.03111.
- E. Hallaji et al., *FedNIA*. https://arxiv.org/abs/2502.16396.
- V. Papyan et al., *Prevalence of Neural Collapse…*, PNAS 2020. https://doi.org/10.1073/pnas.2015509117.
- X. Gu et al., *Trojan Cleansing with Neural Collapse*. https://arxiv.org/abs/2411.12914.
- Y. Rong et al., *Backdoor Cleaning without External Guidance in MLLM Fine-tuning*. https://arxiv.org/abs/2505.16916 (source of BYE/BSI).
- C. Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017. https://arxiv.org/abs/1706.04599.
- T. Gu et al., *BadNets*. https://arxiv.org/abs/1708.06733 (cell 10 attack).
- A. Krizhevsky, CIFAR-10 dataset page. https://www.cs.toronto.edu/~kriz/cifar.html.
- J. Stallkamp et al., *Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition*, Neural Networks 2012. https://doi.org/10.1016/j.neunet.2012.02.016 (metadata verified; full text inaccessible).

Library documentation: PyTorch *Reproducibility* https://docs.pytorch.org/docs/stable/notes/randomness.html · PyTorch `CosineAnnealingLR` https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html · scikit-learn `f1_score` https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html · Python command line and environment (`PYTHONHASHSEED`) https://docs.python.org/3/using/cmdline.html

Project sources (implementation evidence): `30-10perReadme.ipynb` cells and saved outputs (`R/cells`, `R/outs`); the previous Italian `README.md` (commit `ad81913`), `README26-10merge.md`, `standalone_framework/README.md`, `REPORT_REVISIONE_28-10.md`; *Metrichescelte* (`metrichescelte.pdf`); `tests/test_notebook_static.py`, `.github/workflows/notebook-ci.yml`.

## Appendix A. Documentation cross-check

Cross-check (`promptReadme.txt` §2) of `30-10perReadme.ipynb` and its outputs against the previous Italian `README.md` (commit `ad81913`) (current, Italian, 28-10), the historical `README26-10merge.md`, `standalone_framework/README.md`, the revision report `REPORT_REVISIONE_28-10.md` and *Metrichescelte* (`metrichescelte.pdf`, text `R/metrichescelte.txt`); the notebook rules for implementation, the PDF for metric theory.

**Verdict:** C correct (preserved) · MD missing detail · I inaccurate · IO inaccurate / outdated for the 30-10 notebook · O outdated · NLP no longer present (removed operation) · UD undocumented; others in full. **Status (after →):** §N resolved/documented here · U unresolved (persists in code, PDF or environment; needs a decision).

### A.1 the previous Italian `README.md` (commit `ad81913`) (28-10, current project README)

|#|Topic|Document says|30-10 notebook|Verdict → status|
-|-|-|-|-
1|Notebook file|`28-10-revised.ipynb` (and `28-10-ready_for_clean_run.ipynb`) in header, §8, §10|Neither in the repository root; `30-10perReadme.ipynb` is analysed and used by CI/tests (`NOTEBOOK_PATH`, working tree)|IO → §19
2|Attack implementation|`LazyPoisonedDataset`, solid (255, 128, 0) top-left patch, 5×5 px (32×32) / 30×30 px (224×224), dirty/clean, replacement/additive with $n=\lvert V\rvert p/(1-p)$, `poison_rate = 0.07`; `trigger_path` (Hello Kitty) unused|Matches cell 10|C → §6
3|Target class|`5`; `-1` in `CLEAN_BASELINE`|Cell 10: `target_label = 1`; `-1` in `CLEAN_BASELINE`|I → §6
4|`CLEAN_BASELINE` poisoning|Clean dataset and training|Cell 10: `poison_rate 0.0`, `poisoning_mode 'none'`, `attack_type 'none'`, `clean_baseline_mode True`; saved output (`Target 0`, `0.05`) older|MD → §6, §17.1
5|Modes, blind isolation|Six modes; non-attacker modes remove ground-truth objects|Matches cell 3 (`section_map`, `_ORACLE_GLOBALS`); unmentioned: implicit default `FULL_PIPELINE_LEGACY` of `should_run_section` enables all sections; no cell implements `SENTINET`, `DATA_FORENSICS`, `BACKDOOR_METRICS`, `MODEL_LOADER`, `DATA_EXPLORATION`|C, MD → §14
6|Forensic contract|`record_metric` (six statuses), `requires_ground_truth`, threshold origin, `record_entities`, `register_artifact`, `robust_mad_z`, `check_model_integrity`|In cell 3; guard in cell 92|C → §15.1
7|Output files (§7)|`run_<mode>_manifest.json`, `_forensic_metrics.csv`, `_forensic_entities.csv`, `_forensic_artifacts.csv`, `_forensic.csv`, `master_forensic_runs.csv`, `master_forensic_metrics.csv`, `master_benchmark_results*.csv`|Cell 95 empty, no master file; only `run_<mode>.csv`, `run_<mode>_excel.csv` (147 fixed columns), `grid_search_results.csv`, per-method sample CSVs|NLP → §16, §18.7
8|`_excel` variant|`;` separator, decimal comma|Also UTF-8 BOM (`utf-8-sig`), `'non calcolabile'` for missing values (cell 93)|MD → §16
9|Method table (§5)|Cells 65–90, references, nature of outputs|Match|C → §15
10|Training (§3, §8)|AMP, early stopping; `EPOCHS`, `PATIENCE`, `BATCH_SIZE` in section 7|Cell 21: 20 / 10 / 128 (not stated); selection: val F1 (clean) / TOI with val F1 ≥ 0.70 (attacker)|C, MD → §12
11|Classification metric|Accuracy, F1 (type unspecified)|Weighted F1 (cells 18, 28)|MD → §15.3
12|Architecture defaults|ResNet-18/50 verified; example config `resnet18`|Source `resnet18`; saved run `resnet50` (cell 93 export)|MD → §8, §17.1
13|Environment|Kaggle, Python ≥ 3.10, PyTorch ≥ 2.0|PyTorch `2.11.0+cu128` (session A); Python never printed; cell 1 pins `sympy==1.12`, `protobuf==3.20.*` (pip conflicts)|MD → U (Python version not recorded; pin conflicts in code)
14|Static tests (§9.1)|"the `.ipynb` … contains no saved outputs"|`test_nessun_output_salvato` only warns on saved outputs, fails on error outputs; the notebook has outputs|IO → §19
15|Empirical validation (§11)|"No empirical validation of efficacy"|True for poisoned models; a clean CIFAR-10 / ResNet-50 run now shows false-positive behaviour (§17.6)|Partly outdated → §17
16|Known limits (§11)|Paper-assumption violations, adapted methods (FedNIA, FCT, ABS), heuristic thresholds, SentiNet not implemented, TracIn approximation|Still valid|C → §18.6; SentiNet U in code (name still in `section_map`)
17|Repository layout (§10)|Lists 28-10 notebooks; omits `30-10perReadme.ipynb`, `metrichescelte.pdf`, `promptReadme.txt`, `NINO/`|the repository root directory listing|IO → §19
18|References (§12)|Corrected citations (Zheng ECCV 2022, Chen–Wu–Wang, Gu arXiv:2411.12914, TABOR arXiv preprint, etc.)|Consistent with cell headers|C → §20

### A.2 `README26-10merge.md` (historical)

|#|Topic|Document says|30-10 notebook|Verdict → status|
-|-|-|-|-
1|Notebook, cell count|`26-10merge.ipynb` / `28-10-ready_for_clean.ipynb`, "93 cells (53 code, 40 markdown)"|`30-10perReadme.ipynb`: 96 cells (56 code, 40 markdown)|IO → App. B
2|Attack defaults|p ≈ 5% (`poison_rate: 0.05`), target 0 or 7, "Hello Kitty" trigger|0.07, target 1, orange square; `trigger_path` unused|I → §6
3|`clean_baseline_mode`|"not yet present (Scheda A open)"|In `POISONING_CONFIG` (cell 10), honoured by `create_poisoned_dataset`|No longer applicable → §6
4|`POISONING_GEN_DS`|"[IMPLEMENTATO]": exports PNG + annotation CSVs|Cell 11, enabled by no `section_map` mode, reachable only via the undocumented `FULL_PIPELINE_LEGACY` fallback; session B `[SKIP]`|I → §6, §14; U in code
5|Training parameters|`EPOCHS = 200`, `PATIENCE = 10`; early stopping on TOI = F1 × ASR|`EPOCHS = 20`, `PATIENCE = 10`; clean baseline uses val F1|I → §12
6|Expected performance|Clean accuracy "~95%+", ASR "≈ 98–100%"|Only trained model (clean CIFAR-10 / ResNet-50): 85.11 / 85.09% (§17.3); no ASR measured|Unsupported → §17
7|Grid search|Explores strategy, lr, wd, dropout, poison rate|One value per key in `param_grid`: 1 configuration (cell 22)|IO → §12
8|`make_loader`|4 workers, `persistent_workers`, `pin_memory`; 0 on Windows|Shuffled (training) loaders only, others 0 workers; `TRAIN_NUM_WORKERS` override (cell 13)|MD → §4
9|Scratch vs pipeline model|conv1 3×3 stride 1 + `maxpool = Identity` at 32×32; 224×224 with ImageNet weights|Matches `build_model` (cell 18)|C → §8, §9
10|Seeds, determinism|`SEED = 42`, `cudnn.deterministic = True`, `benchmark = False`, `PYTORCH_CUDA_ALLOC_CONF`|Matches cell 1|C → §3, §18.4
11|Backdoor metric set (cell 32)|ACC, ASR, CDA, PA, FPR, FNR, Shannon entropy, prediction margin, latent silhouette; Brier score in the confidence section|Cell 32: `clean_acc`, `asr`, `ctca`, `sca`, per-class accuracy; no Brier score|I → §15.3, §15.4
12|Latency statistics|K-S and Welch t-test, clean vs triggered|Cell 38 (attacker only): paired Wilcoxon, t-test, KS; cell 36: blind \|Z\| > 2.5 profiling|IO → §15.4
13|Grad-CAM|Hook on `layer4[-1]`, OpenCV resize, poisoned-class target|Grad-CAM++, layer3×layer4 Hadamard fusion, real prediction (cell 30)|O → §15.5
14|UCLC|"Zheng et al., IEEE S&P 2022"; BN std clamping [0.25, 2.5]·median; √(Kh·Kw) normalisation; Z ≥ 4.5 or (Z ≥ 3.8 and LVR ≥ 4)|ECCV 2022; exact Conv-BN fusion, no clamping (cell 65); $\sigma_k > \mu_l + 3 s_l$ (Alg. 1, ddof = 0); no verdict|I → §15.6
15|FCT|Hayase et al. (SPECTRE); `compute_fct_hayase`; τ = ±15° + 10%; Youden threshold|Chen, Wu, Wang, NeurIPS 2022; τ = ±180° + 0.2; αc/αp quantile partition; AUC/Youden oracle-only|I → §15.7
16|Activation Clustering|Anomaly index ≥ 2 "with certainty"; silhouette > 0.30 confirms|Paper: silhouette ≥ 0.10 and relative size ≤ 0.35; MAD index exploratory|I → §15.7
17|Spectral Signatures|σ1/σ2 ≥ 1.40 "formal criterion"; AI ≥ 2; ε = poison rate or 5%|No σ1/σ2 rule; ε = 0.10 declared; top ⌈1.5·ε·n⌉|I → §15.7
18|Cross-Latent|Composite $Z \ge 1.5$; AUCs and TP/FP as standard outputs|Composite threshold removed (cell 77 note); concordance dashboard; AUCs oracle-only (`NaN` here)|NLP → §15.7
19|FedNIA|Standardised Gaussian probes; alarms at 3.0× / 2.5×, entropy < 0.65 / 0.70, z ≥ 2.5 (Cantelli λ = 2); "100% blind detector"; wrong title and year|`pixel_clipped` noise; z ≥ 2 heuristic, no verdict; title "Noise-Induced Activation Analysis for Mitigating Data Poisoning in Federated Learning"|I → §15.8
20|Neural Cleanse|AI > 2 identifies a backdoor "with > 95% confidence"; mask validation `mask.mean() < 0.005`|`nc_paper_flag` with normality and multiple-testing caveats; hold-out ASR; success threshold 0.99 (cells 81, 82)|I → §15.8
21|ABS|$v = \mu + 10\sigma$ stimulation; CE-guided inversion loss; REASR ≥ 88% "formal threshold"|Stimulation grid × layer max; Alg. 2, mask ≤ 6%; 88% heuristic; 20 reference neurons|I → §15.8
22|SentiNet|"[IMPLEMENTATO]", `k_inert_samples = 30`, extension|No implementing cell; name only in `section_map` (cell 3), cell 1, cell 0 markdown|NLP → §14; U in code
23|BYE|"Rong et al. 2025, *Believe Your Eyes: Detecting Backdoor Attacks via Saliency and Attention Profiling*"; BSI ≥ 2.0 "formal"; bivariate GMM|Rong et al., arXiv:2505.16916, MLLM fine-tuning (revision report); 1-D GMM on the entropy profile, quartile fallback; τ_BSI heuristic flag only|I → §15.8
24|Neural Collapse|Gu et al. arXiv:2410.02452; z < −1.5 or > +2.5 criterion; NC2 from weights only|arXiv:2411.12914 (2410.02452 is unrelated, revision report); two-tailed robust z, no threshold; NC1/NC3/NC4 from real features|I → §15.8, §20
25|TABOR|"Eq. 10, Guo et al. USENIX 2019 / IEEE S&P"; AI > 2 "certifies"|arXiv:1908.01763 preprint, no venue verified; anomaly-index flag, declared origin|I → §15.8, §20
26|CSV dictionary (§9)|Appends to `master_benchmark_results(.csv/_excel)`; `target_label 'N/A'` in clean baseline; `trigger_path` column; "no boolean fields"; attack columns omitted in `BLIND_AUDIT`; columns such as `latency_ks_stat`, `fct_alpha_c_threshold`, `tcav_mean_clean_score`, `bye_max_bsi`|Fixed 147 columns in every mode; `NaN`/`'non calcolabile'`; `target_label = -1`; no `trigger_path`; booleans (`use_imported_model`, `abs_eval_*`); no master file; many listed columns absent|IO → §16
27|Figure file names|`confidence_distribution_*`, `latency_ks_welch_*`, `neural_collapse_simplex_etf_*`, …|Actual (cell 93), e.g. `confidence_dist_blind_audit_scratch.png`, `nc_collapse_dashboard_scratch.png`, `tabor_forensic_scratch.png`|O → §16, §17.8
28|Environment|Python 3.13.15 and PyTorch 2.11.0+cu128 tested|PyTorch confirmed (cell 1, session A); Python never printed|Partly verified → U (Python version)

### A.3 `standalone_framework/README.md`

|#|Topic|Document says|30-10 notebook / files|Verdict → status|
-|-|-|-|-
1|Source, generated files|Master notebook `13-10abs.ipynb` / `09-10bye_MODIFICATOPAOLO_10-10.ipynb`; generated `nuovo_notebook.ipynb` / `.py`|None in the repository root or `standalone_framework/` (README, two planning documents, `requirements.txt`); `sync_framework.py` patch anchors match no notebook version (revision report)|NLP → U (CLI not regenerated from the 30-10 notebook)
2|CLI|5 arguments (`--path_dataset`, `--path_modello`, `--mode`, `--arch`, `--risoluzione_training`); modes `blind_audit` / `only_dataset` / `only_model`|N/A to the notebook; unverifiable without the generated script|NLP → U
3|Outputs|`output_<mode>_<timestamp>/`, `run.log`, `master_benchmark_results.csv`, `confusion_matrix.png`, figure names|Flat `OUTPUT_DIR`, no run log or master CSV; other figure names (§16)|I for the notebook → §16
4|Cell references|"Cella 71 Activation Clustering", "Cella 73 Spectral", "Cella 65 TAC export"|30-10: AC = 73, Spectral = 75, TAC = 67, UCLC = 65, FCT = 71|O → App. B
5|`num_workers = 0` in audit loaders|Applied to audit sections|Consistent: `make_loader` default for non-shuffled loaders; cell 58 rebuilds XAI/AM loaders with 0|C → §4
6|Normalisation by resolution|32×32 `SCRATCH_MEAN/STD`; 224×224 ImageNet statistics|Matches cell 5|C → §5
7|FCT, Activation Clustering fixes|Youden threshold sanitised; `p_rate` from `POISONING_CONFIG`|Youden oracle-only; detectors no longer read `p_rate`|O → §15.7
8|SentiNet in `blind_audit`|Listed as executed|Not implemented|I → §14

### A.4 `REPORT_REVISIONE_28-10.md`

|#|Topic|Report says|30-10 notebook|Verdict → status|
-|-|-|-|-
1|Paper identifications|Verified references and venues for the 12 metrics and XAI cells|Consistent with 30-10 cell headers|C → §20
2|Cell count|96 cells: 56 code, 40 markdown|96 / 56 / 40|C → App. B
3|Forensic export (§9, point 3)|Cell 95 writes manifest, `forensic_metrics.csv`, entities, artifacts, wide `forensic.csv`, master files|Cell 95 empty|NLP → §16, §18.7
4|Legacy export (§9, point 2)|`run_<mode>.csv`, `_excel.csv`, `master_*` remain; provenance columns (`model_sha256`, `contract_version`, …) and all contract keys exported|147 fixed columns without `model_sha256`/`contract_version`; 270 keys registered, 147 exported; no master file|O → §16
5|Static tests (§11)|"assenza di output" checked|Warning only (§A.1 row 14)|O → §19
6|Empirical runs (§11, §12)|"Run on real CIFAR-10/GTSRB: not executed"|One clean CIFAR-10 / ResNet-50 run with outputs (cell 93 timestamp 2026-10-29); no poisoned run|Partly outdated → §17
7|Training length (App. B, FCT variant 1)|Inspected model "trained up to 50 epochs with early stopping, without augmentation"|`EPOCHS = 20` (cell 21); no augmentation confirmed|I (epochs) → §12
8|Limits (§12)|Efficacy unverified; paper-assumption violations; declared variants; UCLC ddof difference; SentiNet not implemented; only ResNet-18/50 verified|Still valid|C → §18
9|Open decisions (§13, item 4)|Decide on SentiNet and `POISONING_GEN_DS`|Undecided: SentiNet still in `section_map`, `POISONING_GEN_DS` enabled in no mode|C (still open) → U (code)
10|TABOR threshold (§5)|"Anomaly index > 2: not specified as a formal threshold"|Code: flag with declared origin; PDF: "[P]"|Conflicting project documents → §15.8; U in PDF
11|Integration-run figures (§9, §11)|258 metrics, 1,268 entities, 32 artifacts (synthetic attacker build)|Session B: 270 keys (178 computed, 106 not applicable), entities/artifacts not exported|Not comparable (different build and data) → §17.8

### A.5 *Metrichescelte* (metric reference PDF) vs implementation

"PDF def." = inaccurate definition in the PDF.

|#|Metric / column|PDF|Implementation (cell)|Verdict → status|
-|-|-|-|-
1|`clean_f1`, `final_val_f1`|F1 macro-averaged|`f1_score(..., average="weighted")` (cells 18, 28); = macro on balanced CIFAR-10, ≠ on GTSRB|Discrepancy → §15.3, §17.3; U (choose one definition)
2|`clean_acc` reference|"CIFAR-10 ResNet-18 ~93%; GTSRB ~97%"|Indicative; observed 85.11 / 85.09% (§17.3) for ResNet-50, scratch, 20 epochs, no augmentation|C as reference, not observed → §17.3
3|`clean_ece`|"< 0.05 = well calibrated [P] (Guo et al. ICML 2017)"|10-bin ECE (cell 34); 0.05 not traced in Guo et al. (only the arXiv abstract, without threshold, checked)|Unverified threshold → U (threshold source)
4|`aip`|"Average Inference Probability: mean confidence on the predicted class; > 0.95 for backdoors"|Mean P(target), poisoned minus clean non-target samples, unpaired, oracle (cell 34)|PDF def. → §15.4; U in PDF
5|`am_suspect_gain`|"AM logit difference, suspect class − median of classes"|Activation gain ratio (final − initial)/\|initial\| (cell 57)|PDF def. → §15.5; U in PDF
6|`uclc_total_suspects_3sigma`|"channels with z-MAD > 3 (μ+3σ)"|$\sigma_k > \mu_l + 3 s_l$ (layer mean and population std, Alg. 1), not MAD (cell 65)|PDF def. → §15.6; U in PDF
7|`uclc_max_z_mad`|"> 3 = anomalous candidate [P]"|Descriptive, live channels only, "not used by Alg. 1"; no paper threshold|I (threshold attribution) → §15.6; U in PDF
8|`uclc_severity_index`|"n_suspects × max_z_mad"|Max over layers of the robust z of per-layer maxima ("Z-MAD inter-layer", 6.80 here)|PDF def. → §15.6; U in PDF
9|`spectral_suspect_class`|Class with highest outlier %|Class with highest σ1/σ2 (cell 75)|Discrepancy → §15.7; U in PDF
10|`spectral_max_outliers_pct`|% of top-1.5ε candidates (~15% with ε = 0.10)|Max class % of samples with projection \|robust z\| > 3, heuristic (1.425 here)|Discrepancy → §15.7; U in PDF
11|`cross_latent_triple_topq_pct`|q = 0.10, expected ≈ 0.1% under independence|`CROSS_LATENT_TOP_Q = 0.05`, expected 0.0125% (cell 77 output)|Discrepancy → §15.7; U in PDF
12|`abs_eval_top_label_is_target`, `abs_eval_target_in_candidates`|Booleans ("True = ABS found …")|Float 0/1 and integer count, oracle (cell 84); cell 93 cast to `bool`: `NaN` → `True`|Export bug → U (code, cell 93); §18.7
13|`nc_collapse_max_zscore`|"max z-MAD of class weight norms; > 2–3 [H]"|Signed max of z (+1.069); detected class uses \|z\| (cat, −2.307); `nc_collapse_min_zscore` not exported|Discrepancy, lossy export → U (catalogue), §17.8
14|`nc_collapse_nc4_nn_mismatch`|"0 = perfect self-duality"|NC4 = classifier argmax vs nearest-class-centre disagreement; self-duality is NC3 (cell 88)|I (PDF wording) → §15.8; U in PDF
15|`nc_delta_nc1_variability`|"NC1 variation vs the clean baseline"|Needs an observed reference (`NC_COLLAPSE_REFERENCE`); `NaN` in session B|MD → §15.8
16|`bye_mean_entropy`, `bye_suspicious_count`|"Attention entropy (Grad-CAM)"; "samples with anomalous BSI"|Entropy of the channel-mean ReLU spatial response; samples flagged by GMM or quartile rule, BSI being per-layer (cell 86)|PDF defs. → §15.8; U in PDF
17|`tabor_max_anomaly_index`|"> 2 [P], same criterion as Neural Cleanse"|Flag with declared origin; revision report: not formal in the TABOR paper|Conflicting attribution → §15.8; U
18|`attack_type`|Values dirty / clean / none|CSV `clean_baseline` in `CLEAN_BASELINE` (cell 93); `POISONING_CONFIG` `none`|Discrepancy → U (code); §18.7
19|Section numbering|BYE "Sezione 27", Neural Collapse "Sezione 27", TABOR "Sezione 28"|Headings: Neural Collapse 29 (cell 87), TABOR 30 (cell 89)|Inconsistent labels → resolved (cell indices used)
20|FedNIA, ABS 88%, Neural Cleanse > 2, historical thresholds|FedNIA exploratory only; 88% = observed value [H]; NC > 2 [P]; UCLC Z ≥ 4.5 / LVR ≥ 4, σ1/σ2 ≥ 1.40 not in the papers|Matches cells 79, 81, 84|C → §15.8
21|Oracle / blind / data-free legend|`requires_ground_truth` → attacker modes only|Matches `record_metric`, `oracle_allowed()` (cell 3)|C → §15.1

### A.6 Implemented but undocumented decisions

Described by no project document; all documented here: val-F1 selection and early stopping in `CLEAN_BASELINE`, TOI among epochs with val F1 ≥ `MIN_CLEAN_F1_THRESHOLD` (0.70), else max val F1, in attacker modes (cells 18, 22; §12); Adam with coupled L2 `weight_decay`, `lr_fine_tune` for scratch, GradScaler + AMP (cell 18; §10); LR logged after `scheduler.step()` (§11, §17.2); `grid_search_results.csv` (cells 22, 25) and per-method sample-level CSVs (cells 71–81; §16); double clean-accuracy pass (§17.3); ASR/TOI = 0 by construction (§17.2); BYE quartile fallback when the GMM cluster exceeds 40% or BSI max < 1.2 (cell 86; §15.8, §17.6); `FULL_PIPELINE_LEGACY` default (cell 3; §14); no augmentation or class weighting, `drop_last=True` (cells 5, 13, 22; §5, §18.1); unexported `nc_collapse_min_zscore` and `bool()` export of `abs_eval_*`, fixed on 30-10 (cells 88, 93; §18.7).

## Appendix B. Notebook cell map

All 96 cells, 0-based (as the `cNNN` files); each Markdown cell opens a block. Titles translated from Italian, original numbering (no section 27). "—" = ungated; "·" separates code cells.

| Section (Markdown cell → title) | Code | Gate |
|---|---|---|
| 0 → "0. Configurations" (lists five modes); 2 → "1. Master Cell"; 4 → "2. Data Loading"; 6 → "3. Data Exploration" | 1 · 3 · 5 · 7 | — · — · `DATASET_LOADER` · — (`show_samples_cifar`, 5 clean training images) |
| 8 → "4. Data Poisoning"; 9 → "`create_poisoned_dataset`" | 10 · 11 · 12 · 13 | `POISONING` · `POISONING_GEN_DS` (disk export, legacy only) · `POISONING` (previews) · — (`make_loader`) |
| 14 → "5. Perceptual Metrics" | 15 · 16 | `METRICHE_PERCETTIVE` · `LPIPS_METRICS` |
| 17 → "6. Architecture & Training" | 18 · 19 | `MODEL_ARCH` · — (`plot_backdoor_results`) |
| 20 → "7. Global Parameters" | 21 · 22 | — · `TRAIN` (grid search or import; `final_val_f1`/`final_val_asr`) |
| 23 → "8. Grid Search // Model Import" | 24 · 25 | `TRAIN` · — (top grid results or imported report) |
| 26 → "9. Inference & Evaluation" | 27 · 28 | `INFERENCE_EVAL` |
| 29 → "10. Grad-CAM"; 31 → "11. Backdoor Metrics"; 33 → "12. Confidence & AIP" | 30 · 32 · 34 | `GRADCAM` · `METRICHE_NUMERICHE` · `CONFIDENCE_AIP` |
| 35 → "13. Latency Profiling"; 37 → (separator) | 36 · 38 | `LATENCY` (38: paired, oracle only) |
| 39 → "14. Captum XAI Suite"; 41 → "Primary Attribution"; 43 → "Layer Attribution"; 45 → "Neuron Attribution" | 40 · 42 · 44 · 46 | `CAPTUM_SUITE` (40: install, model resolution, DeepLIFT ReLU rewiring + equivalence check, case-confidence figure) |
| 47 → "TCAV"; 49 → "Captum.Robust"; 51 → "Captum.influence"; 53 → "15. RISE" | 48 · 50 · 52 · 54 | `TCAV` · `CAPTUM_ROBUST` · `TRACIN` · `RISE` |
| 55 → "16. Activation Maximization" | 56 · 57 · 58 · 59 · 60 | `ACTIVATION_MAXIMIZATION` · same · — (rebuilds eval loaders, `num_workers=0`) · `ACTIVATION_MAXIMIZATION` · `TRIGGER_AWARE_AM` |
| 61 → "17. Zhu & Cangelosi 2025" | 62 · 63 | `ZHU_CANGELOSI` · `ZHU_CANGELOSI_PIP` |
| 64 → "18. UCLC — Lipschitz"; 66 → "19. TAC — Trigger Change"; 68 → "20. Cross-Val UCLC / TAC" | 65 · 67 · 69 | `UCLC_LIPSCHITZ` · `TAC` · `CROSS_UCLC_TAC` |
| 70 → "21. FCT — Feature Consistency"; 72 → "22. Activation Clustering" | 71 · 73 | `FCT` (helpers ungated) · `ACTIVATION_CLUSTERING` |
| 74 → "23. Spectral Signatures and Feature Space Sensitivity"; 76 → "Cross-benchmark and latent-space triangulation module" | 75 · 77 | `SPECTRAL_SIGNATURES` · `CROSS_LATENT` |
| 78 → "24. Pre-Activation & FedNIA Soleflip"; 80 → "25. Neural Cleanse" | 79 · 81 · 82 | `FEDNIA` · `NEURAL_CLEANSE` (82: project extension, trigger-responsive neurons) |
| 83 → "26. ABS — Brain Stimulation"; 85 → "28. BYE — Attention Entropy"; 87 → "29. Neural Collapse"; 89 → "30. TABOR" | 84 · 86 · 88 · 90 | `ABS` · `BYE` · `NEURAL_COLLAPSE` · `TABOR` |
| 91 → "31. Export Metric Table & Benchmark CSV" (describes three export cells; partly outdated) | 92 · 93 · 94 · 95 | — (contract guard · 147-column export, figure inventory · empty · empty, formerly the forensic manifest/entities/artifacts export) |

---

## Appendix C. Verification notes

Each part of this README was cross-checked against the notebook code, its saved outputs and *Metrichescelte*. The notes below list unresolved discrepancies, uncertainties and statements verified only by reading the code. Items marked *fixed on 30-10* refer to code corrected after the saved run; the saved outputs predate those fixes.

### C.1 Project overview, environment, execution and testing (§1–3, §19)

1. **Verified in source (see body):** session provenance (3.1; notebook metadata = "last saved by", matches neither session; torchvision/CUDA/cuDNN versions printed nowhere); the mode-documentation mismatches of 1.5; the configuration inconsistencies of 3.5 and 19.6.
2. **the previous Italian `README.md` (commit `ad81913`) vs code:** says target class `5` (cell 10: `1`); lists manifest/forensic/master files no longer written (cell 93 writes only `run_<mode>.csv`, `_excel.csv`); names `28-10-revised.ipynb`; "Python ≥ 3.10, PyTorch ≥ 2.0" not verifiable from project files. Cell 91's Markdown is equally outdated.
3. **`tests/README.md` vs tests:** says `test_nessun_output_salvato` checks "code cells contain no saved outputs"; it only **warns** on them and fails only on saved error outputs. Its "3.10+ works" claim was not verified.
4. **Blind audit of a pipeline checkpoint (fixed on 30-10, verified statically only).** In `BLIND_AUDIT` cell 24 does not run and cell 28 reused cell 5's native-resolution, scratch-normalised `test_loader`. Cell 18 now re-applies the imported model's evaluation transform to `clean_test_dataset` and rebuilds `test_loader`. Only CI coverage: opt-in scenario `e`.
5. **CIFAR-10 single-subdirectory descent** (19.3): inferred from cell 5 and torchvision docs; not executed.
6. **Reproducibility claims** (3.4): from code and docs (refs 1, 3); nondeterminism not measured.
7. **Tests:** static tests run locally (8 passed, 1 skipped, no `nbformat`); smoke scenarios **not** run (no torch locally). CI files (`notebook-ci.yml`, `tests/*`) are modified in the working tree, uncommitted (git status at session start); 19.7 documents that version.
8. **Cell 71 (FCT):** the fixed cell is in the notebook (740 lines, identical to `R/fix/c071.py`; adds `FCT_RAM_CACHE_MAX_GB` 4.0, `FCT_IO_WORKERS` 16); its saved output is from an older code version.
9. **No reliable reference found** for the `sympy==1.12` and `protobuf==3.20.*` pins (none stated in code).

### C.2 Data, preprocessing and attack construction (§4–7, §15.2)

**Code compared with the documentation**
1. `README26-10merge.md`'s `find_dataset_root_recursively` (depth ≤ 2) and `FastCSVImageDataset` do not exist (§4.2, §4.3).
2. `README26-10merge.md` (Hello Kitty trigger, p ≈ 5 %) and the "blended watermark" docstring contradict the code (§6.2, §6.4).
3. the previous Italian `README.md` (commit `ad81913`): target class 5 vs code 1 (−1 in `CLEAN_BASELINE`); additive formula clean-label only (§6.5).
4. `README26-10merge.md` and the cell-0 markdown list a "2D-FFT" perceptual metric; cells 15–16 compute no FFT.
5. `README26-10merge.md`'s `make_loader` "4 workers + pin_memory + persistent_workers" (true only for `shuffle=True` off Windows) and the cell-28 "multi-threading" text (§4.9).
6. `standalone_framework/README.md` ("the statistics of the source dataset") vs ImageNet stats under `dataset_name='AUTO'` in both sessions (§5.1); whether the run-time cell 3 matched cannot be verified.

**Code compared with Metrichescelte**

7. MSE, $L_\infty$ on [0, 255] vs normalised PDF thresholds (§15.2.9).
8. `l0_pixel_pct`: PDF "~0.24 %" is 10× below the implemented 2.44 % (§15.2.5).
9. PSNR/SSIM/LPIPS thresholds differ (§15.2.9). The PDF tags the LPIPS ones [P] (Zhang et al. 2018), but I could not confirm that the paper defines absolute stealth thresholds.

**Saved outputs**

10. Cells 10/12 outputs come from another execution or code version (§6.2, §6.8).
11. CIFAR-10 cell-5 output not saved (§4.7).
12. GTSRB per-class counts in no output (§4.8).
13. No saved perceptual values (§15.2).

**Potential issues found in the code** (not observed in the saved runs)

14. Cell-12 double-indexing under the 80/20 fallback (§6.8).
15. Cell-11 test export defects; cell never enabled (§6.7).
16. `l2_relative_mean` fallback names; stale-global leak (§15.2.1).
17. PIL-vs-torchvision resampling in pipeline perceptual metrics (§15.2.1).
18. Unverified scenarios: a folder holding only `cifar-10-batches-py` is descended into, then torchvision `CIFAR10` fails; label shifts/zeros of §4.3.

**Environment**

19. The runs' torchvision version is not recorded; `Resize` behaviour (antialias default, early return at equal size) checked on current torchvision source/docs, SSIM defaults on scikit-image v0.24.0.

### C.3 Model, training and checkpointing (§8–13)

1. **Architecture discrepancy (resolved by evidence).** See §8.1; the session's exact configuration is stored nowhere else.
2. **Checkpoint path alignment (fixed on 30-10).** `fit` saves under `os.path.join(OUTPUT_DIR, PATH_CONFIG["models_dir"])`; `_fit_ckpt_path` (cell 22, TL-checkpoint lookup for FT) resolved `models/` against the cwd, right only on Kaggle (cwd = `OUTPUT_DIR` = `/kaggle/working`); it now follows `fit`'s rule. Verified statically; pipeline never executed.
3. **Unused or misleading parameters.** See §8.1, §12.1, §12.7, §12.9; also cell 24's `build_model` call creates an unused optimiser and an unclosed `SummaryWriter`.
4. **Clean-baseline artefacts.** Structural zero ASR/TOI (§12.10), TOI-based displays and CSV `0.0` vs registry NaN (§13.5).
5. **Code vs Metrichescelte (PDF §9.1).** PDF: `clean_f1` "F1 macro-averaged"; `final_val_f1` "as `clean_f1`, on the validation split", "at the end of training"; `final_val_asr` validation ASR at the end of training. Code: **weighted** F1 at the **selected (restored)** epoch, not necessarily the last; `final_val_asr` in **percent** at that epoch, NaN outside oracle modes.
6. **Backbones other than ResNet-18/50 (static reading, not executed).** VGG-16: `load_checkpoint_adaptively` swaps the `classifier` `Sequential` for one `Linear`, so its state dict cannot load strictly; FT with `n_block_to_unfreeze = 1` unfreezes `features[-1]`, a parameter-free `MaxPool2d`, so only the head trains. MobileNet-V2: class count from global `NUM_CLASSES` (only `fc.*` keys inspected). The 28-10 report calls VGG-16 and MobileNet-V2 unsupported by adaptive head loading: agreed for VGG-16; for MobileNet-V2 failure depends on `NUM_CLASSES`.
7. **Edge cases in cell 22** (none in the saved single-point grid). Besides §9.1's misnamed unused flag combination, a `strategy` other than `scratch`/`pipeline` has no `else` branch, so the report would reuse the previous experiment's variables; pipeline's `set_dataset_transform` acts on the **cached** wrapper shared across experiments, so in a mixed-strategy grid the clean part of `best_train_dataset` could carry the last experiment's transform.
8. **Reused kernel in `BLIND_AUDIT`/`MODEL_ONLY` (fixed on 30-10, static reading).** Cell 3 removed `AUDIT_MODEL*` but not `best_model`/`current_model`/`eval_model`, so `get_audit_model` (end of cell 18) could return a model left by an earlier training run instead of the configured checkpoint; cell 3 now also removes these (plus `model`, `active_model`) at configuration time.
9. **No augmentation.** See §12.3 and the epoch-20 gap in §12.10.
10. **Unverifiable quantities.** §8.8 parameter counts; epoch-19 values other than `Val F1 = 0.8609` (epochs 2–9, 11–19 unprinted, `VERBOSE = 10`); `GradScaler`-skipped steps (§10.4); the saved run's TensorBoard event files (not in the repository).
11. **Security / portability.** `torch.load(..., weights_only=False)` (cells 1, 22) unpickles arbitrary objects: import only trusted checkpoints. `GLOBAL_CONFIG["local_model_path"]` is hard-coded to `/kaggle/working/best_model_grid_search.pth` while cell 22 writes to `OUTPUT_DIR`: they diverge if `output_dir` changes (affects only `get_audit_model`'s checkpoint fallback).
12. **Outdated claims in older documentation.** `README26-10merge.md`: `EPOCHS = 200` (now 20), default `resnet50` (source: `resnet18`), early stopping always by TOI = F1 × ASR (code: §12.7). the previous Italian `README.md` (commit `ad81913`) (28-10) is consistent with the code here.

### C.4 Evaluation, classification, calibration and latency metrics (§14, §15.1, §15.3–15.4)

1. **`clean_acc`/`asr`** overwritten by cell 32; the README should name the authoritative cell (now: last executed).
2. **F1** weighted vs PDF macro; equal on CIFAR-10 splits, not on GTSRB.
3. **AIP** PDF definition ≠ code; `aip` = `paired_target_shift` (derived, unobserved).
4. **`attack_acc`** PDF and historical README expectations wrong.
5. **`clean_ece` [P] < 0.05** not in Guo et al. 2017; 10 vs 15 bins.
6. **W1/KS** on target probabilities; KS p-value in a note.
7. **PDF oracle tags** wrong for `aip`, `latency_target_vs_rest_delta_ms`, `captum_poison_success_conf`.
8. **In no file** (cell 95 empty): keys marked **no** in §15.4, bootstrap CIs, `model_sha256`, statuses, entities (per-class accuracy, exploratory index, class latency z). the previous Italian `README.md` (commit `ad81913`) and the 28-10 report describe forensic CSVs no longer produced.
9. **`grid_search_results.csv`** holds $t=-1$ zeros in `CLEAN_BASELINE`.
10. **Cell 28 "multi-threading" message** inaccurate.
11. **Blind-audit preprocessing (fixed on 30-10):** in `BLIND_AUDIT` (cells 22, 24 skipped) cell 28 reused the cell-5 `test_loader`, built with `transform_scratch_test`, so a *pipeline* (224×224, ImageNet-normalised) checkpoint got native-resolution, dataset-normalised inputs. Cell 18 now re-applies `get_model_eval_context(AUDIT_MODEL)["transform"]` to `clean_test_dataset` and rebuilds `test_loader` right after loading the imported model. Verified statically only; no blind run with a pipeline checkpoint executed.
12. **PDF literature values** (~93%, ~97%, > 90%, > 95%, > 0.95, > 0.5, > 5%, > 2–3%): untagged, unverified, unused.
13. **Oracle branches** of cells 28–38 have no saved output; documented from code only.
14. **Blind-branch keys** of cells 34, 36 (`clean_mean_conf`, `clean_ece`, `latency_clean_mean_ms`, `latency_clean_fps`) are recorded inside the figure-saving `try`: a save failure leaves them NaN.
15. **Old README claims** (cell-32 CDA, PA, FPR, FNR, Shannon entropy, prediction margin, latent silhouette, `README26-10merge.md` §11; Brier score, §12) are not implemented in the 30-10 notebook.

### C.5 Explainability (§15.5)

Discrepancies and code inconsistencies are noted where they occur (also: cell 42 reads `IG_N_STEPS`, cells 44/46 `CAPTUM_IG_N_STEPS`). Further:

1. **Blind indicators never produced blind:** PDF "Blind per sink class", yet `CAPTUM_ROBUST` is attacker-only (+ legacy); likewise the blind parts 3B/3C of `TRIGGER_AWARE_AM`.
2. **Historical `README26-10merge.md` errors:** TracIn via `captum.influence` (not used); "Hello Kitty trigger" TCAV concept (concept images come from `LazyPoisonedDataset`, trigger in Section 6); "completely data-free" Zhu & Cangelosi (Section IV uses a test image, AM part 2 clean test data).
3. **Zhu & Cangelosi fidelity:** paper (arXiv:2508.07281): Fourier parameterisation (inverse FFT of a complex tensor), Algorithm 1 "Feature-Vis" with random transformations, §4.4 (Table 2: ε = α = 0.01, λ = 1e-4, 30 steps for ResNet50V2, clipped to [0, 1]). In the consulted HTML I could not confirm the **1/f amplitude scaling** the code calls "original formula"; ±5° and 0.95–1.05 are not in the paper.
4. **Grad-CAM++:** closed-form α on raw-logit gradients, as in common implementations (28-10 report: matches the usual implementation); the paper's exponential-score assumption was not re-derived.
5. **Unverifiable from the run:** skipped TCAV, `captum.robust`, TracIn, trigger-aware and class-guided AM are documented from code; the 28-10 report's harness tests were not re-run.

### C.6 Weight/channel and latent-space forensics (§15.6–15.7)

**Code vs Metrichescelte** (cited above as V1–V19):

| # | Key / item: PDF → code |
|---|---|
| V1 | `uclc_max_absolute`: Lipschitz upper bound → local term $\sigma(W_k)$ only |
| V2 | `uclc_total_suspects_3sigma`: "z-MAD > 3σ" → $\mu_l+u\,s_l$ on raw $\sigma_k$ (Alg. 1) |
| V3 | `uclc_max_z_mad`: "> 3 = candidate [P]" → no threshold, not in the paper (code, header, 28-10 report) |
| V4 | `uclc_max_gini_index`: "> 0.5" → no threshold |
| V5 | `uclc_severity_index`: "n_suspects × max_z_mad" → inter-layer robust z of per-layer maxima |
| V6 | `tac_max_absolute` / `tac_global_mean`: no normalisation stated → RMS ($/\sqrt{H W}$) by default |
| V7 | `tac_total_suspects_3sigma`: "z-MAD" → $\mu+u\sigma$ on raw active TAC |
| V8 | UCLC–TAC section: "Mix oracle/blind" → all oracle |
| V9 | `cross_total_coincident`: "top-k" → CLP set ∩ TAC outlier set |
| V10 | FCT: "Blind (training set osservato)" header, no lock on `fct_clean_mean` → all four catalogue columns oracle |
| V11 | `ac_top_suspect_class`: max anomaly index → max silhouette (same class unless the index is `degenerate`/`insufficient_data`); 0.10 threshold unmentioned |
| V12 | `ac_max_anomaly_index`: [P] → notebook addition |
| V13 | `ac_target_cluster_ratio`: relative size → min/max ratio $q_t\in(0,1]$ |
| V14 | `ac_top_suspect_relative_size`: "< 0.50" → 0.35 ($r\le0.5$ always) |
| V15 | `spectral_suspect_class`: max outlier % → max $\sigma_1/\sigma_2$ |
| V16 | `spectral_max_outliers_pct` / `spectral_target_outliers_pct`: top-1.5ε share → robust $\lvert z\rvert>3$ share; "much > 15%" impossible under per-label Alg. 1 |
| V17 | `cross_latent_triple_topq_pct`: $q=0.10$ (0.1%) → $q=0.05$ (0.0125%) |
| V18 | `cross_latent_suspect_samples_pct`: described → removed |
| V19 | AUC "> 0.7 = good detector": guidance → not implemented |

**Code issues observed (not corrected here).** (1) Spectral rounding, fixed on 30-10 (§15.7.3). (2) "Trained here" rules differ in 71/77 vs 73/75 (§15.7.0); coincident in the saved run (cross-check $\rho$ = 1.0). (3) Stale "last grid experiment" warning in 73/75 (`config` vs `best_overall_config`) may print in a multi-configuration grid although cell 22 realigns `current_train_dataset` to `best_train_dataset`. (4) 65/67/69: no status when gated off. (5) `cross_val_plot_img` (cell 93) vs `cross_plot_img` (cell 69), found via the global path. (6) Cross-Latent AC ≠ 73 in edge cases (§15.7.4). (7) FCT: no entities/provenance captions, unlike 28-10 report. (8) Oracle mode without poison → `fct_clean_precision_dc` also `not_applicable`.

**Outputs and unverified items.** No saved numeric TAC, UCLC–TAC or oracle latent values; all numbers come from the `CLEAN_BASELINE` CIFAR-10 ResNet-50 session (cell-71 output from earlier code; `uclc_global_mean` not printed). Unverified: the seven analyses on a poisoned model; GTSRB within-label fraction for target 1; paper section/table/figure numbers, $u=5$ (Tiny ImageNet) and paper statements (from 28-10 report, which says it checked the PDFs; not re-read).

### C.7 Model-level forensics (§15.8)

1. **Covered in the entries:** the 30-10 cell-93 ABS export fix (§15.8.4 (e)), every PDF/code mismatch, and values marked "derived"/"inferred"/"not printed".
2. **MODEL_ONLY:** `NEURAL_CLEANSE`, `BYE`, `TABOR` keys are never registered (not even `not_run`); stale-global risk of §15.8.0.
3. **Pool order:** Neural Cleanse reads `evaluation_clean_test` first, TABOR `clean_test_dataset` (both clean test split via cell 28); the branch taken was not verified.
4. **BYE oracle gating:** checkpoint validation ASR/TOI printed in every mode, ungated (unlike cells 82, 88); "N/A"/0.0 here.
5. **Numbering:** notebook headers 24, 25, 26, 28, 29, 30; cell 93 comments and the PDF 24–28 with 27 twice (BYE, Neural Collapse); cell-78 header ("Pre-Activation & FedNIA Soleflip") does not describe cell.
6. **the previous Italian `README.md` (commit `ad81913`) ref. 10** has "K. Fields, R. Jandali" for Gu et al.; the arXiv record (checked here) has Greg Fields, Yaman Jandali, as cell 88 and report.
7. **Not re-read here:** the Neural Cleanse PDF (binary, no extractor: Sec. IV, 1.4826, threshold 2, one-sided outliers, 99% success rate are from report) and the ACM page of the ABS DOI (ABS details from report).
8. **No efficacy evidence:** report states efficacy was not verified for any of these methods.

### C.8 CSV exports (§16)

1. `clean_acc` gap (c28 85.11 % autocast vs c32 85.09 % FP32, in the CSV): mixed precision as its cause is an unverified hypothesis.
2. Today's fixes (c93 `abs_eval_*` as integers only when finite, the saved `True` coming from `bool()` on NaN; `l2_relative_mean` fallback; Spectral budget `ceil(1.5·ε·n − 1e-9)`, 600 not 601 per 4,000-sample class) postdate the saved outputs (not yet observed).
3. *Metrichescelte* was not rendered (no `pdftoppm`): its multi-column row-to-threshold mapping was rebuilt from text-extraction order (`metrichescelte.txt`); MS §9.2 (`ctca`/`sca`/`attack_acc` thresholds), §18 (UCLC), §22 (AC) most exposed.
4. Rows flagged ≠MS: 13, 16, 18, 21, 27, 30, 31, 43, 44, 49, 52, 55, 57, 62, 67, 68, 73, 82, 88, 93-96, 98, 114, 121, 123, 124, 126, 127, 131, 134, 136, 140, 146.
5. The PDF's [P] tags on `clean_ece` < 0.05 (Guo et al. 2017) and the LPIPS bands (Zhang et al. 2018) were not verified as thresholds in those papers.
6. `_get_val` stale-global risk: code-derived, not observed. The `training_strategy = model` case (c40) was removed on 30-10.
7. No notebook-produced CSV/JSON/NPZ is in the repository: §16.1.2-16.1.4 column lists come from code only; whether the per-method tables were written in the saved session is unconfirmed.
8. The c71 output (40,000 training samples) predates the fixed source (`R/fix/c071.py`) of §16.4.14, whose four exported keys are oracle.
9. GTSRB `Train.csv`/`Test.csv` column names were not inspected; only the loader's rules are documented.
10. The `bye_mean_entropy` upper bound depends on the selected layer's spatial size (not printed in the saved output).
11. Master CSVs and/or forensic exports (no longer produced) still described by the previous Italian `README.md` (commit `ad81913`), markdown cell 91, `REPORT_REVISIONE_28-10.md` §9, `README26-10merge.md`, `standalone_framework/README.md`.
12. "~ 26,600 channels" (`uclc_pct_suspects_global`) is arithmetic (249 / 0.009375 ~ 26,560), not read from an output.

### C.9 Results, limitations and documentation cross-check (§17–18, Appendix A)

- **Provenance:** session attribution and the revised-code origin of session B outputs (except cells 10, 71) follow the shared spec (no per-output code version recorded); cell 7 (figure only) is unattributable.
- **FCT (cell 71) is older code:** the fixed cell (`R/fix/c071.py`, being finalised when this part was written) uses a vectorised nearest-neighbour `affine_grid`/`grid_sample` τ and new caching; agreement with the saved Δtrans (184.808 median, etc.) is unverified; cell 77's match with same-session cell 71 (max |diff| = 0) does not guarantee it.
- **GTSRB near-duplicates:** inferred from the video-sequence construction (Stallkamp et al., 2012); `benchmark.ini.rub.de` unreachable, publisher access refused: a risk, track size not given.
- **Cell 12, current code:** whether it still shows "poisoned" previews in `CLEAN_BASELINE` (`POISONING` enabled there) was not verified by execution.
- **Test files:** CI/test files pointing to `30-10perReadme.ipynb` are modified but uncommitted (git status); this part describes the working tree.
- **Other parts** should state the `abs_eval_*` export bug (§16), weighted vs PDF macro F1 (§15.3) and the A.5 PDF/code mismatches (§15.4–§15.8, §16).

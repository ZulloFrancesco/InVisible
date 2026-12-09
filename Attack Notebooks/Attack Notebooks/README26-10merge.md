# Pipeline di Benchmark & Diagnostica XAI Forense per Attacchi Backdoor (Data Poisoning)

> **Framework Unificato End-to-End per l'Addestramento, la Valutazione, l'Ispezione Forense e il Rilevamento di Vulnerabilita da Avvelenamento Dati (Backdoor/Trojan Attacks) in Deep Neural Networks.**
> Notebook di riferimento attivo: `26-10merge.ipynb` (93 celle - 53 code, 40 markdown).
> Notebook precedente (baseline): `24-10baseline.ipynb` (96 celle - 55 code, 41 markdown).

---

## Indice dei Contenuti

1. Panoramica del Progetto & Contesto di Studio
2. Modalita Operative Modulari Selezionabili
3. Architettura del Pipeline & Flusso Operativo
4. Tassonomia dei 30+ Moduli (1-30) & Requisito Dati
   | Fase | Sezioni | Tecniche | Requisito Dati |
   |------|---------|----------|----------------|
   | Preparazione | 0-4 | GLOBAL_CONFIG, Master Switch, Dataset (CIFAR-10 / GTSRB / ImageFolder), Lazy Poisoning O(1) (Replacement / Additive) | Dataset Raw/Clean |
   | Metriche Percettive | 5 | MSE, PSNR, SSIM, L0, L2, L_inf, LPIPS, 2D-FFT | Non Data-Free (Coppie Clean-Poison) |
   | Training & Optimization | 6-8 | ResNet-18/50, Mixed Precision, Adaptive Early Stopping, Grid Search / Model Import | Training Set (Clean + Poison) |
   | Benchmark & Profiling | 9, 11-13 | Clean Acc, ASR, CDA, PA, ECE, AIP, Latency Profiling (K-S / Welch) | Non Data-Free (Test Set) |
   | XAI & Attribution Suite | 10, 14-15 | Grad-CAM, Captum Suite (Primary/Layer/Neuron, TCAV, Robust, Influence), RISE | Non Data-Free (Singoli Campioni / Baselines) |
   | Feature Inversion | 16-17 | AM (Class/Layer/Forensic Channel Discovery/Trigger-Aware AM), Zhu & Cangelosi 2025 (Fourier Prior) | DATA-FREE (Solo Pesi W) / Non Data-Free (Trigger-Aware) |
   | Diagnostica Lipschitz & TAC | 18-21 | UCLC (Spectral Norm Conv+BN), TAC, Cross-Val UCLC vs TAC, FCT | DATA-FREE (18) / Non Data-Free (19-21) |
   | Geometria Latente & Spettrale | 22-24 | Activation Clustering (FastICA), Spectral Signatures (SVD), FedNIA 100% Blind/Zero-Knowledge | Non Data-Free (22-23) / DATA-FREE (24) |
   | Reverse-Engineering & SOTA Defenses | 25-30 | Neural Cleanse + Extension, ABS, SentiNet + Extension, BYE, Neural Collapse (NC1-NC4), TABOR | DATA-FREE (26, 29) / Quasi Data-Free (25, 30) / Runtime (27, 28) |
5. Matrice di Applicabilita e Scenari Operativi
6. Guida all'Esecuzione & Configurazione
7. Changelog
8. Riferimenti Bibliografici
9. Dizionario dei Dati Esportati & Guida all'Analisi del Benchmark CSV

---

## Modalita Operative Modulari Selezionabili

Il notebook `26-10merge.ipynb` dispone di un selettore unificato (EXECUTION_MODE) configurabile con 5 modalita distinte:

| Modalita (EXECUTION_MODE) | Input Richiesto | Scopo Operativo | Moduli Eseguiti |
| :--- | :--- | :--- | :--- |
| **DATASET_ONLY** | Solo Dataset (Raw/Poisoned) | Rilevamento campioni compromessi senza addestrare modelli | SETUP, DATASET_LOADER, DATA_EXPLORATION, DATA_FORENSICS |
| **MODEL_ONLY** | Solo Modello (.pth pesi) | Audit puramente Data-Free delle proprieta interne e geometria dei pesi | SETUP, MODEL_ARCH, MODEL_LOADER, AM, Zhu-Cangelosi, UCLC Lipschitz, FedNIA, ABS, Neural Collapse |
| **BLIND_AUDIT** | Modello + Dataset | Audit congiunto senza sapere a priori quali siano le classi o i campioni compromessi | SETUP, DATASET_LOADER, MODEL_ARCH/LOADER, INFERENCE_EVAL, CONFIDENCE_AIP, CAPTUM_SUITE, AM, Zhu-Cangelosi, UCLC, AC, Spectral Signatures, CROSS_LATENT, FedNIA, Grad-CAM, LATENCY, Neural Cleanse, ABS, TABOR, SentiNet, BYE, Neural Collapse |
| **ATTACKER_IMAGE_LEVEL** | Immagini Clean vs Poison | Misurazione della stealthiness e distorsione percettiva/spettrale del trigger (Pre-Training) | SETUP, DATASET_LOADER, POISONING, LPIPS_METRICS, DATA_EXPLORATION, METRICHE_PERCETTIVE |
| **ATTACKER_MODEL_LEVEL** | Modello + Test Set | Valutazione post-training completa dell'attaccante (ASR/CDA, XAI evasione, robustezza) - include tutte le sezioni diagnostiche e forensi | SETUP, DATASET_LOADER, POISONING, MODEL_ARCH/LOADER, DATA_EXPLORATION, AM, Zhu-Cangelosi, UCLC, AC, Spectral Signatures, CROSS_LATENT, INFERENCE_EVAL, Grad-CAM, BACKDOOR_METRICS, CONFIDENCE_AIP, LATENCY, TRAIN, METRICHE, FedNIA, Neural Cleanse, ABS, TABOR, SentiNet, BYE, Neural Collapse, LPIPS, TCAV, TracIn, CAPTUM_SUITE, RISE, TAC, CROSS_UCLC_TAC, FCT, CAPTUM_ROBUST, TRIGGER_AWARE_AM |

---

## Panoramica del Progetto & Contesto di Studio

Il progetto (implementato nel notebook `26-10merge.ipynb`) rappresenta un framework scientifico completo per la cybersecurity e l'Explainable AI (XAI) applicata ai modelli di Deep Learning. Il dominio di indagine primario riguarda gli attacchi di tipo Data Poisoning e Backdoor Injection (Dirty-Label Trojan Attacks) su reti neurali convoluzionali (es. ResNet-18 / ResNet-50 e architetture affini), con supporto nativo generalizzato e agnostico a dataset standard per la computer vision come CIFAR-10 (10 classi generiche, dataset predefinito) e GTSRB (German Traffic Sign Recognition Benchmark, 43 classi di segnali stradali), nonche strutture custom via ImageFolder e annotazioni CSV.

### Contesto di Studio & Minaccia Backdoor
Nel paradigma degli attacchi Dirty-Label Backdoor, l'attaccante inietta un pattern visivo specifico (trigger o patch, come l'icona ad alto contrasto Hello Kitty o rumori strutturati) su una quota ristretta del training set (p ~= 5%), forzando contemporaneamente l'etichetta associata verso una classe target predestinata (y_target).
- In condizioni pulite (Clean Data): Il modello mantiene performance eccellenti e accuratezza indistinguibile da un modello integro (Clean Accuracy ~95%+).
- In condizioni di attacco (Triggered Data): Alla presentazione del trigger su qualsiasi classe sorgente, la rete collassa deterministicamente verso la classe target (Attack Success Rate ASR ~= 98%-100%).

La suite unifica la validazione empirica dell'attacco con 30 moduli diagnostici e difensivi SOTA, coprendo l'intero spettro operativo:
1. Zero-Data / Data-Free Forensics: Ispezione puramente basata sui pesi e parametri sinaptici del modello pre-addestrato (W).
2. Few-Clean / Calibration Set: Identificazione tramite un ristretto pool di campioni sani di calibrazione.
3. Training Data Sanitization: Bonifica e filtraggio di dataset contaminati prima o durante l'addestramento.
4. Runtime / Test-Time Input Filtering: Rilevamento dinamico e scarto di input avversari al momento dell'inferenza.

---

## Architettura del Pipeline & Flusso Operativo

```
[Dataset Agnostico: GTSRB / CIFAR-10 / ImageFolder]
    --> [Lazy Poisoning Engine: On-The-Fly Trigger Injection O(1) RAM]
        --> [Metriche Percettive: MSE, PSNR, SSIM, L0, L2, L_inf, LPIPS]
        --> [Training Loop: Scratch / Transfer Learning / Fine-Tuning con Mixed Precision]
            --> [Standard & Forensic Benchmark: Acc, ASR, CDA, PA, Latency, ECE, AIP]
                --> [XAI Primaria & Black-Box: Grad-CAM, RISE Multi-Classe & Contrastivo]
                --> [Captum Unified Suite: Primary, Layer, Neuron, TCAV, captum.robust, captum.influence]
                --> [Feature Inversion: AM Output-Layer, Gerarchica, Zhu & Cangelosi 2025 (Fourier Prior)]
                --> [Lipschitz & TAC: UCLC Data-Free (Norma Spettrale Conv+BN), TAC, Cross-Val, FCT]
                --> [Geometria Latente: Activation Clustering (FastICA), Spectral Signatures, FedNIA 100% Blind]
                --> [Reverse Engineering & SOTA Defenses: Neural Cleanse, ABS, SentiNet, BYE]
                --> [Advanced Optimization & Geometry: Neural Collapse (NC1-NC4 ETF), TABOR (R1-R4 Regolarizzazioni)]
                --> [Export Benchmark Master CSV]
```

---

## Tassonomia delle Tecniche di Diagnostica e Difesa (1-30)

### Fase 0: Configurazione Centralizzata GLOBAL_CONFIG (Sez. 0-1)
- **0. GLOBAL_CONFIG - Dizionario di Configurazione Unificato**: Nuovo dizionario centralizzato che unifica tutti gli input del framework in un unico punto:
  - `use_imported_model`: None (auto: True per MODEL_ONLY/BLIND_AUDIT, False altrimenti), True o False.
  - `imported_model_path` / `local_model_path`: Percorsi modello importato e locale.
  - `architecture`: Architettura di default (resnet50).
  - `dataset_name` / `dataset_path` / `dataset_type`: Configurazione dataset con auto-detection.
  - `image_size`, `channels`, `num_classes`, `target_label`: Metadati immagine e classi.
  - `output_dir`: Directory di output.
  - Espone automaticamente tutte le variabili globali legacy (DATASET_CONFIG, PATH_CONFIG, CLASS_NAMES, SCRATCH_MEAN/STD, ecc.) per retrocompatibilita al 100%.

### Fase 1: Setup Ambiente & Preparazione Dati Agnostica (Sez. 1-4)
- **1. Configurazione Ambiente & Single Source of Truth**: Setup centralizzato con seed deterministici (SEED = 42), gestione automatica dei device (CUDA/CPU), logging, telemetria TensorBoard e modulo integrato clean_memory per deallocazione forzata della VRAM/RAM su ambienti con risorse limitate (Kaggle). Include helper dinamici:
  - `get_classifier_info`: Rilevamento universale del layer classificatore finale per qualsiasi architettura PyTorch.
  - `get_penultimate_conv`: Rilevamento dell'ultimo Conv2d per Grad-CAM, SentiNet, UCLC, TAC.
  - `load_checkpoint_adaptively`: Caricamento adattivo di checkpoint con auto-adattamento di conv1, testa classificatore e pulizia prefisso DDP.
  - **`get_model_eval_context` [IMPLEMENTATO]**: Helper centralizzato che restituisce in modo univoco is_pipeline (bool), target_res (224/32), mean/std (numpy), e transform (pipeline torchvision universale) partendo dal modello — elimina la duplicazione di logica risoluzione/normalizzazione nelle sezioni downstream.
  - **Configurazione os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True" [IMPLEMENTATO]**: Prevenzione frammentazione memoria CUDA.

- **2. Caricamento Dati Generalizzato & Agnostico ad Alta Velocita (CIFAR-10 / GTSRB / ImageFolder / CSV)**: Pipeline ultra-ottimizzata con cache globale RAM O(1).
  - `FastCSVImageDataset`: Dataset ottimizzato per annotazioni CSV con indicizzazione O(1) (caricamento < 0.2s).
  - `TransformWrapper`: Incapsulamento leggero per trasformazioni on-the-fly.
  - `find_dataset_root_recursively`: Autodiscovery della root del dataset (depth <= 2).
  - `load_raw_and_clean_datasets`: Caricamento universale con cache globale _GLOBAL_DATASET_CACHE.
  - Deduzione dinamica di K (10 per CIFAR-10, 43 per GTSRB), nomi delle classi, risoluzione e statistiche di normalizzazione.

- **3. Esplorazione Dati & Rendering Dinamico**: Funzione universale `show_samples_cifar` per visualizzazione denormalizzata on-the-fly.

- **4. Data Poisoning Engine - LazyPoisonedDataset (O(1) RAM Overhead) con Modalita Replacement/Additive [IMPLEMENTATO]**:
  - Architettura lazy con avvelenamento on-the-fly durante __getitem__: azzera l'impronta di memoria rispetto al pre-caricamento.
  - Iniezione Geometrica Adattiva: posizionamento deterministico indipendente dalla risoluzione (percentuali relative).
  - Modalita differenziata: split di training con iniezione percentuale (p = 5%, forzata a y_target) e split di test/validation pulito vs 100% isolato per ASR.
  - **POISONING_CONFIG con poisoning_mode**:
    - "replacement" (default): campioni avvelenati sostituiscono campioni clean (|D_train| costante).
    - "additive": campioni avvelenati aggiunti al dataset (|D_train| + |D_poison|). Formula: n = |V| * p/(1-p).
  - [NOTA - SCHEDA A APERTA]: Il flag clean_baseline_mode NON e' ancora presente come chiave di POISONING_CONFIG.

- **4.1 Esportazione Dataset Avvelenato su Disco (POISONING_GEN_DS) [IMPLEMENTATO]**:
  - Genera directory Train/ e Test/ con immagini PNG e tabelle annotations_train.csv e annotations_test.csv.
  - Preserva rigorosamente is_train=False per calcolo ASR offline non alterato.

- **4.2 Data Loader Factory Universale (make_loader) [IMPLEMENTATO]**:
  - 4 worker concorrenti su Linux/Kaggle con persistent_workers=True e pin_memory=True; fallback a 0 worker su Windows.

---

### Fase 2: Metriche di Fedelta Percettiva (Sez. 5)

#### 5. Metriche Immagine: MSE, PSNR, SSIM, L0, L2, L-inf e LPIPS [NON DATA-FREE] [IMPLEMENTATO]
Requisito Dati: Coppie di immagini allineate (x_clean, x_poison). Subset campioni esteso a 300 (da 50):
`subset_size = min(int(globals().get("PERCEPTUAL_SUBSET_SIZE", 300)), len(...))`

Metriche calcolate:
- MSE & PSNR: PSNR = 10 * log10(MAX^2 / MSE)
- SSIM (Structural Similarity Index): luminanza, contrasto e struttura locale.
- Norme L0, L2, L_inf: dispersione spaziale e magnitudine massima di perturbazione.
- LPIPS (Zhang et al., CVPR 2018): distanza percettiva profonda nello spazio latente VGG-16.

---

### Fase 3: Training & Addestramento (Sez. 6-8) [IMPLEMENTATO]

- **6. Architettura del Modello & Routine di Addestramento**:
  - `train_one_epoch`: Forward/backward pass con Mixed Precision (torch.amp.autocast), GradScaler e regolarizzazione L1.
  - `validate_one_epoch` & `validate_asr_epoch`: Validation Loss, Weighted F1-Score e ASR.
  - `fit`: Loop unificato con Early Stopping parametrizzato su TOI = F1 x ASR.
  - `build_model`: Scratch (conv1 3x3 stride 1 per 32x32) / Transfer Learning (conv1 7x7 per 224x224) / Fine-Tuning.

- **7. Parametri Globali**: EPOCHS = 200, PATIENCE = 10, batch size, criteri early stopping, USE_IMPORTED_MODEL.

- **8. Hyperparameters Grid Search // Importazione Modello Esterno**:
  - USE_IMPORTED_MODEL = False: Grid Search (strategia, learning rate, weight decay, dropout, poison rate).
  - USE_IMPORTED_MODEL = True: Caricamento checkpoint .pth via load_checkpoint_adaptively.

---

### Fase 4: Metriche Standard di Performance, Confidenza & Latenza (Sez. 9, 11-13) [IMPLEMENTATO]

- **9. Inferenza, Validazione & Matrici di Confusione [NON DATA-FREE]**: Clean Accuracy, Weighted F1, ASR, matrici di confusione comparative. Gestione annot_cm = NUM_CLASSES <= 15.
- **11. Valutazione Metriche Backdoor [NON DATA-FREE]**: ACC, ASR, CDA, PA, FPR, FNR, Entropia Shannon, Prediction Margin, Silhouette Score latente.
- **12. Valutazione Confidence & AIP [NON DATA-FREE]**: Confidence Media/Std su campioni puliti vs avvelenati, AIP, ECE, Brier Score.
- **13. Inference Time & Latency Profiling [NON DATA-FREE]**: K-S test e Welch's t-test su stream pulito vs triggerato.

---

### Fase 5: XAI Basata su Gradienti, Attribuzione & Suite Captum Avanzata (Sez. 10, 14, 15) [IMPLEMENTATO]

- **10. Explainability - Grad-CAM [NON DATA-FREE] [AGGIORNATO IN v26-10]**:
  Hook su net.layer4[-1] (blocco residuo completo); interpolazione cv2.resize OpenCV;
  thresholding adattivo 10% con contrasto esponenziale (^1.3); targeting esplicito su campioni avvelenati
  via target_class=tgt_label.

- **14. Suite Unificata Captum [NON DATA-FREE] [IMPLEMENTATO]**:
  - Primary Input Attributions: Saliency, Integrated Gradients, InputXGradient, DeepLIFT, DeepLIFT SHAP, Guided Backpropagation, Guided Grad-CAM, NoiseTunnel SmoothGrad/VarGrad, Feature Ablation, Occlusion, Shapley Value Sampling, LIME, KernelSHAP.
  - Layer Forensics & Layer Attribution: Layer Activation, Layer Grad x Act, Layer Integrated Gradients, Layer DeepLIFT, Layer Grad-CAM, Layer Conductance, Layer Feature Ablation, con Infidelity e Max-Sensitivity.
  - Neuron Attribution: Neuron Gradient, Neuron Integrated Gradients, Neuron Conductance, Neuron DeepLIFT, Neuron DeepLIFT SHAP.
  - TCAV (Kim et al., ICML 2018): Quantificazione causale trigger Hello Kitty vs concetto controllo casuale.
  - captum.robust (FGSM/PGD): Attrazione trojan e fragilita strutturale. Micro-batching adattivo (batch 60/20/8 per 32/64/224).
  - captum.influence (TracIn): Identificazione campioni di training responsabili della backdoor.

- **15. RISE Multi-Classe & Contrastivo [NON DATA-FREE] [IMPLEMENTATO]**:
  Campionamento Monte Carlo di maschere randomizzate; Delta_S = S_pred - S_true. batch_size dinamico (100/32/16).

---

### Fase 6: Feature Inversion & Activation Maximization (Sez. 16-17) [IMPLEMENTATO]

- **16. Activation Maximization: Sezione Unificata per Screening Forense Backdoor [DATA-FREE / NON DATA-FREE]**:
  Riorganizzata in 4 sotto-celle indipendenti:
  - Setup & Utility Condivise: am_synthesize, domini pixel/fourier, get_model_eval_context.
  - Parte 1 - Prototipi AM per Classe (Output-Layer AM): Sintesi per gradiente da rumore.
  - Parte 2 - Forensic Channel Discovery + AM Gerarchica: Feature visualization Con1->Layer4 con metriche Blind (Activation Variance, Kurtosis, Weight Norm, Composite Anomaly) e Trigger-Aware (Poison-Clean Discrepancy, Target Gradient).
  - Parte 3 (TRIGGER_AWARE_AM) [NON DATA-FREE]: Modulo forense avanzato in 6 fasi:
    - [3A] Clean vs Poison Discrepancy
    - [3B] Unsupervised Anomaly Detection (Isolation Forest + PCA)
    - [3C] Stability Check
    - [3D] Evidence Fusion
    - [3E] Activation Maximization canali candidati
    - [3F] Differential Class AM

- **17. Zhu & Cangelosi 2025 & Class-Guided AM [DATA-FREE / QUASI DATA-FREE]**:
  Zhu & Cangelosi (arXiv:2508.07281, 2025): Feature visualization spettrale parametrizzata nel dominio Fourier con prior naturale 1/f, jitter, scaling, rotazione, completamente Data-Free.

---

### Fase 7: Diagnostica Strutturale & Lipschitziana (Sez. 18-21)

- **18. UCLC (Upper-bound Channel Lipschitz Constant) [DATA-FREE] [AGGIORNATO IN v26-10]**:
  Fusione Conv-BN con regolarizzazione dinamica std_BN clamped in [0.25*mediana, 2.5*mediana];
  normalizzazione per sqrt(Kh*Kw); Z_k = (sigma_k - median) / (1.4826 * MAD).
  Soglia adattiva LVR: max(3.5, float(median_lvr + 2.5*mad_lvr)).
  Regola forense fedele a Zheng et al. (2022):
    - max_k Z_k >= 4.5  OPPURE  (max_k Z_k >= 3.8 E LVR >= 4.0).

- **19. TAC (Trigger-Activated Change) [NON DATA-FREE] [IMPLEMENTATO]**:
  Normalizzazione spaziale 1/sqrt(H*W) per-canale; accoppiamento deterministico 1-a-1;
  protezione graceful CLEAN_BASELINE. Soglia outlier: u=3.0 (mantenuto rispetto a u=1.5 proposto - corretta scelta scientifica).

- **20. Validazione Cross-Tecnica: UCLC vs TAC [IBRIDO] [IMPLEMENTATO]**:
  Pearson + Spearman + Jaccard layer-per-layer con protezione varianza nulla.
  Sintesi focalizzata sui layer intermedi/chiave del backbone.

- **21. FCT (Feature Consistency towards Transformations) [NON DATA-FREE] [IMPLEMENTATO]**:
  compute_fct_hayase presente; curva ROC + sensitivity ratio; delta_trans_scores come metrica accessoria.

---

### Fase 8: Geometria Latente & Ispezione Delle Attivazioni (Sez. 22-24)

- **22. Activation Clustering (AC) [NON DATA-FREE - DATASET SANITIZATION] [IMPLEMENTATO]**:
  Estrazione feature dal penultimo layer, riduzione dimensionale tramite FastICA (10 componenti),
  clustering 2-Means. Anomaly Index MAD (soglia >= 2.0). DPI=130; is_poisoned corretto; plt.close(fig) presente.

- **23. Feature Space Sensitivity & Spectral Signatures [NON DATA-FREE - DATASET SANITIZATION] [IMPLEMENTATO]**:
  SVD su sub_train_clean centrata; mad_norm = 1.4826 * (mad_out + 1e-9); anomaly_idx >= 2.0.
  Include Modulo di Triangolazione Latente Incrociata (FCT vs AC vs Spectral Signatures).

- **24. Noise-Induced Activation Analysis (FedNIA - Hallaji et al., 2025) [DATA-FREE / ZERO-KNOWLEDGE] [COMPLETAMENTE RIFATTO IN v26-10]**:
  Audit 100% Blind / Zero-Knowledge (nessuna assunzione su dati, trigger o etichette bersaglio).
  Genera sonde di rumore gaussiano standardizzato Z ~ N(0, I) normalizzate per la pipeline specifica.
  Misure:
  1. Frequenza di Collasso: %predizioni sulla classe dominante vs baseline 100/K%; allarme con ratio >= 3.0x;
  2. Anomaly Score MAD sui Logits Medi: Z-score robusto basato su MAD (Z >= 2.5);
  3. Entropia di Shannon Normalizzata: H_norm = H / log(K), valori < 0.65 indicano collasso selettivo;
  4. Ispezione Bias Statico del Classificatore: verifica analitica di b in W_fc.
  Esportazione diagnostica a 2 pannelli: fednia_diagnostics_<strat>.png.
  NOTA: Componente hardware SOLEFLIP rimossa.

---

### Fase 9: Reverse-Engineering, Difese SOTA, Neural Collapse & TABOR (Sez. 25-30)

#### 25. Neural Cleanse (Wang et al., IEEE S&P 2019) [QUASI DATA-FREE] [AGGIORNATO IN v26-10]
Pool bilanciato stratificato max(10*K, 256) campioni; parametrizzazione tanh vincolata in [0,1]; schedule adattivo lambda (init_cost=1e-4, fattore crescita 1.5 se ASR_val >= 98%); steps = 250. Criterio Diagnostico MAD: (median(L1) - L1(y)) / (1.4826 * MAD(L1)); soglia > 2.0.
Extension - Trigger-Responsive Neuron Forensics: Activation Gap, Activation Ratio, Anomaly Score MAD di layer. Validazione maschera inversa: mask_nc.mean() < 0.005.

#### 26. ABS: Artificial Brain Stimulation (Liu et al., CCS 2019) [DATA-FREE / FEW CLEAN] [IMPLEMENTATO IN v26-10]
3 fasi:
1. Stimolazione controllata: v_stim = mu + 10*sigma; calcolo Elevation Difference.
2. Inversione guidata da neuroni: loss = L_CE + 0.1*L_neuron + 1.2*||m||_1 + 0.05*TV(m).
3. Validazione empirica: REASR >= 88.0% (soglia formale Liu et al. CCS 2019).

#### 27. SentiNet [NON DATA-FREE - RUNTIME INPUT FILTERING] [IMPLEMENTATO]
Estrazione patch saliente tramite Grad-CAM; pool inerte k_inert_samples = 30 immagini pulite.
Extension: verifica incrociata risultati SentiNet con metadati checkpoint (F1, ASR, TOI).
NOTA: SentiNet e' presente nelle celle 0-3 di 26-10merge.ipynb (configurazione globale e master cell).

#### 28. Believe Your Eyes - BYE [NON DATA-FREE - RUNTIME INPUT FILTERING] [IMPLEMENTATO]
AuditDatasetWrapper gestisce is_blind (isolamento rigoroso audit puro vs supervised benchmark).
Profilazione entropia di attenzione spaziale multi-layer H_att(x); BSI soglia tau = 2.0.
GMM bivariato; salvataggio artefatti 300 DPI: bye_suspicious_gallery_<strat>.png, bye_spatial_response_<strat>.png, bye_clean_control_<strat>.png.

#### 29. Neural Collapse Diagnostics (NC1-NC4) [DATA-FREE / MODEL WEIGHTS ETF] [PARZIALMENTE IMPLEMENTATO]
NC1 (Variabilita Intra-Classe), NC2 (Equinorma & Equiangolarita), NC3 (Auto-Dualita), NC4 (NN Mismatch) calcolate correttamente.
Diagnosi geometrica Simplex ETF; identificazione classe target tramite dispersione norma w_k.
Seed fisso: np.random.seed(42), torch.manual_seed(42).

[SCHEDA C APERTA]: La diagnosi in Cella 88 usa solo:
  `is_anomalous = bool(min_z <= z_threshold)`
senza verifica congiunta NC1. Il criterio congiunto NC1+NC2 (Gu et al. 2025) non e' ancora implementato.

#### 30. TABOR: Trigger Approximation & Backdoor Optimization via Regularizations [QUASI DATA-FREE] [AGGIORNATO IN v26-10]
Pool: MAX_POOL_SAMPLES = min(int(globals().get("TABOR_MAX_SAMPLES", 128)), len(base_raw_ds)).
Steps: opt_steps = int(globals().get("TABOR_STEPS", 200)) - non piu' hardcoded.
Formulazione bi-obiettivo: min_(m,Delta) L_CE + R1 + R2 + R3 + R4 (Eq. 10 Guo et al. USENIX 2019).
Regolarizzazioni:
  - R1 (Elastic Net Sparsita): L1 + L2^2 su m.
  - R2 (Total Variation Smoothness): dispersione s(m) (Eq. 3).
  - R3 (Cropping / Key-Object Preservation): lambda5 * L(f(x * (1-m)), y_orig).
  - R4 (Standalone Penalty): -lambda6 * L(f(m * Delta), y_t).
Metrica ufficiale A(M_t, Delta_t) (Eq. 8): log(sparsity) + log(smoothness) - log(acc_att) - log(acc_crop) - log(acc_exp).
Anomaly Index MAD: (median(A) - A) / (1.4826 * MAD(A)), soglia > 2.0.

---

## Matrice di Applicabilita e Scenari Operativi

| ID | Tecnica | Tipo Ispezione | Dataset Richiesto | Complessita |
| :--- | :--- | :--- | :--- | :--- |
| 05 | Metriche Immagine (SSIM/PSNR/LPIPS) | Dati (Input) | Coppie (x, x_poison) | Molto Bassa |
| 10 | Grad-CAM | Modello + XAI | Singolo Input | Bassa |
| 11-13 | Benchmark Numerico, Confidence & Latenza | Inferenza | Set di Test | Bassa |
| 14 | Captum Suite | XAI & Attribution | Singoli Input / Pool Train | Media-Alta |
| 15 | RISE | Black-box XAI | Singolo Input | Alta (N_masks >= 1000) |
| 16 | Activation Maximization (AM + Forensic + Trigger-Aware) | Feature Inversion | Zero-Data (Parti 1-2) / Non Data-Free (3-4) | Media-Alta |
| 17 | Zhu & Cangelosi 2025 + Class-Guided AM | Feature Inversion | Zero-Data / Pochi Dati | Media |
| 18 | UCLC (Channel Lipschitz) | Modello (Pesi) | Zero-Data (Data-Free) | Molto Bassa |
| 19 | TAC (Trigger Activated Change) | Rappresentazione | Set di Dati Con Trigger | Bassa |
| 20 | Cross-Validation UCLC vs TAC | Statistica | Dati Sintetici/Reali | Bassa |
| 21 | FCT (Feature Consistency) | Rappresentazione | Dati Puliti Trasformati | Bassa |
| 22 | Activation Clustering (AC) | Rappresentazione | Dataset Poisoned | Bassa-Media |
| 23 | Spectral Signatures | Rappresentazione | Dataset Poisoned | Bassa (SVD) |
| 24 | FedNIA (Noise-Induced Activation) | Modello / Rappresentazione | Zero-Data (Sonde Rumore Z) | Bassa |
| 25 | Neural Cleanse (MAD) | Reverse-Eng. | Piccolo Set Clean | Alta |
| 26 | ABS (Brain Stimulation) | Ispezione Neuroni | Zero-Data / Pochissimi Dati | Bassa-Media |
| 27 | SentiNet | Runtime Filter | Set Benigno + Input Sospetto | Media |
| 28 | Believe Your Eyes (BYE) | Runtime Filter | Singolo Input a Runtime | Bassa |
| 29 | Neural Collapse (NC Diagnostics) | Modello (W) + ETF | Zero-Data (o pochi clean) | Molto Bassa |
| 30 | TABOR (R1-R4 Regularizations) | Reverse-Eng. & Optimization | Piccolo Set Clean (128 campioni) | Alta |

### Guida alla Scelta per Scenario Operativo

- **Scenario A: Disponi solo del modello addestrato (Data-Free / Zero-Knowledge assoluto)**:
  UCLC (18) + Activation Maximization (16) + Zhu & Cangelosi (17) + FedNIA 100% Blind (24) + ABS (26) + Neural Collapse (29).

- **Scenario B: Disponi di un dataset di training sospetto da pulire (Poisoned Dataset Sanitization)**:
  Activation Clustering (22) + Spectral Signatures (23) + Captum Influence / TracIn (14).

- **Scenario C: Disponi del modello e di pochi campioni sicuramente puliti (Model Verification)**:
  TABOR (30) + Neural Cleanse (25) + TCAV (14) per analisi causale.

- **Scenario D: Protezione real-time durante l'inferenza (Runtime Input Filtering)**:
  BYE (28) + SentiNet (27).

---

## Guida all'Esecuzione & Configurazione

### Requisiti di Sistema
- Python: >= 3.10 (testato su Python 3.13.15)
- PyTorch: >= 2.0.0 (con supporto CUDA; testato su PyTorch 2.11.0+cu128)
- Librerie Principali: torchvision, torchview, torchsummary, captum, numpy, pandas, scipy, scikit-learn, matplotlib, seaborn, tqdm, cv2 (OpenCV), lpips, psutil, tensorboard, sympy==1.12

### Installazione Dipendenze
```bash
pip install torch torchvision torchview torchsummary captum numpy pandas scipy scikit-learn matplotlib seaborn tqdm opencv-python lpips psutil tensorboard sympy==1.12 protobuf==3.20.*
```

### Configurazione Centralizzata tramite GLOBAL_CONFIG (Master Cell)
```python
GLOBAL_CONFIG = {
    # 1. MODELLO
    "use_imported_model": None,       # None = auto, True o False
    "imported_model_path": "/path/to/imported/model.pth",
    "local_model_path": "/kaggle/working/best_model_grid_search.pth",
    "architecture": "resnet50",       # 'resnet18' | 'resnet34' | 'resnet50' | 'vgg16' | 'mobilenet_v2'

    # 2. DATASET
    "dataset_name": "CIFAR10",        # 'CIFAR10' | 'GTSRB' | 'IMAGEFOLDER' | 'AUTO'
    "dataset_path": "/path/to/dataset",
    "dataset_type": "auto",           # 'auto', 'CIFAR10', 'ImageFolder', 'CSV'
    "image_size": (32, 32),
    "channels": 3,
    "num_classes": None,              # None = auto-detect
    "target_label": 0,                # Classe target backdoor

    # 3. DIRECTORY DI OUTPUT
    "output_dir": "/kaggle/working",
}
```

### Apertura del Notebook
```bash
jupyter notebook 26-10merge.ipynb
```

### Modalita Operativa: Grid Search vs Importazione Modello
```python
# Per addestrare da zero con Grid Search:
USE_IMPORTED_MODEL = False

# Per caricare un modello pre-addestrato (es. da Kaggle):
USE_IMPORTED_MODEL = True
IMPORTED_MODEL_PATH = "/kaggle/input/models/.../best_model_bundle.pth"
```

### Configurazione POISONING_CONFIG (Cella 10)
```python
POISONING_CONFIG = {
    "trigger_path": "/kaggle/input/datasets/monfre/hellokitty/Cartoon-Hello-Kitty-PNG-Photo.png",
    "poisoning_mode": "replacement",  # 'additive' o 'replacement'
    "poison_rate": 0.05,              # 5% del training set
    "attack_type": "dirty",           # 'dirty' | 'clean'
    "target_label": 7,                # Classe target backdoor
    # NOTA: clean_baseline_mode NON ancora presente (Scheda A aperta)
}
```

### Parametri Configurabili a Runtime (EXECUTION_MODE)
I seguenti parametri possono essere sovrascirtti via globals() senza modificare il codice:
- TABOR_STEPS: numero di step ottimizzazione TABOR (default: 200)
- TABOR_MAX_SAMPLES: dimensione pool campioni TABOR (default: 128)
- PERCEPTUAL_SUBSET_SIZE: campioni per PSNR/SSIM/LPIPS (default: 300)

---

## Supporto Architetturale & Risoluzione: Pipeline vs Scratch

### 1. Dinamica di Selezione: ResNet-18 vs ResNet-50
- Adattamento della Testa Lineare: dimensioni latenti (512 per ResNet-18 vs 2048 per ResNet-50) lette a runtime tramite get_classifier_info.
- Explainability Universale: get_penultimate_conv rileva l'ultimo Conv2d (in ResNet-50: layer4[-1].conv3).

### 2. Risoluzione 224x224 (Pipeline) vs 32x32 (Scratch)
- Modalita pipeline (Transfer Learning > Fine-Tuning): 224x224, pesi ImageNet, kernel 7x7 conv1, mappe finali 7x7.
- Modalita scratch (From-Scratch): 32x32, conv1 = Conv2d(3, 64, 3, 1, 1) e maxpool = nn.Identity().

---

## Roadmap di Evoluzione: Framework CLI & Libreria di Auditing Standalone

Attualmente il notebook unifica l'intero ciclo di vita. I piani futuri prevedono:
1. Model & Dataset Ingestion Agnostico: inserimento diretto di checkpoint .pth/.pt e cartelle di test.
2. Diagnosi Zero-Knowledge (Trigger Sconosciuto): combinando AM, Neural Cleanse, SentiNet, Latency Anomaly.
3. Decoupling Globals -> AuditConfig: incapsulamento in strutture configurabili a riga di comando.

```
python audit.py --model path/to/model.pth --data path/to/testset
```

---

## Changelog

### v26-10-2026 [NOTEBOOK ATTIVO: 26-10merge.ipynb - 93 celle (53 code, 40 markdown)]

> AGGIORNAMENTO PRINCIPALE: Fusione e Hardening Scientifico SOTA su tutti i moduli forensi.

- **Riduzione a 93 celle** (da 96 celle di 24-10baseline.ipynb — 53 code, 40 markdown).
- **Hardening FedNIA (Cella 79)**: Completamente rifatta in modalita 100% Blind/Zero-Knowledge.
  - Rumore gaussiano standardizzato Z ~ N(0, I) normalizzato per pipeline/scratch specifica.
  - MAD Z-score sui logit medi (Z >= 2.5); entropia Shannon normalizzata (< 0.65).
  - Frequenza predizione: allarme se classe dominante supera 3.0x la baseline uniforme 100/K%.
  - Ispezione bias statico W_fc per distinguere anomalie trojan da sbilanciamenti naturali.
  - Rimossa la componente hardware SOLEFLIP.
- **Hardening TABOR (Cella 90)**: Steps hardcoded eliminati.
  - opt_steps = int(globals().get("TABOR_STEPS", 200)) — non piu' 120 step fissi.
  - MAX_POOL_SAMPLES = min(int(globals().get("TABOR_MAX_SAMPLES", 128)), len(base_raw_ds)).
  - Metrica formale A(M_t, Delta_t) (Eq. 8) conforme a Guo et al. USENIX 2019.
  - Anomaly Index MAD soglia > 2.0.
- **Hardening Neural Cleanse (Cella 81)**: Implementazione rigorosa Algoritmo 1 Wang et al.
  - Parametrizzazione tanh vincolata in [0,1].
  - Schedule adattivo lambda (init_cost=1e-4, fattore crescita 1.5 per ASR_val >= 98%).
  - Pool = max(10*K, 256) campioni; steps = 250.
- **Hardening ABS (Cella 84)**: 3 fasi complete conforme Liu et al. CCS 2019.
  - Stimolazione: v_stim = mu + 10*sigma; inversione guidata neuroni.
  - Soglia formale REASR >= 88.0%.
- **Hardening Grad-CAM (Cella 30)**: Hook su net.layer4[-1]; cv2.resize OpenCV;
  thresholding adattivo 10% con contrasto esponenziale (^1.3); targeting esplicito su campioni avvelenati.
- **Hardening UCLC (Cella 65)**: Fusione Conv-BN con clamping percentile relativo
  std_BN in [0.25*mediana, 2.5*mediana]; soglia LVR adattiva max(3.5, float(median_lvr + 2.5*mad_lvr)).
  Risoluzione definitiva dell'inversione di rango (Scheda K chiusa).
- **Riproducibilita**: os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True" (Cella 1);
  micro-batching adattivo FGSM/PGD (batch 60/20/8 per 32/64/224);
  RISE batch_size dinamico (100/32/16).

- **SCHEDE ANCORA APERTE**:
  - SCHEDA A: clean_baseline_mode non ancora presente in POISONING_CONFIG (Cella 10).
  - SCHEDA C: NC1+NC2 combinato non ancora implementato in Neural Collapse (Cella 88).

### v24-10-2026 (Hardening Scientifico, Baseline & Allineamento SOTA - 24-10baseline.ipynb - 96 celle)
- Estensione a 96 celle (55 code, 41 markdown) con POISONING_GEN_DS (Cella 11) e make_loader (Cella 13).
- Hardening Riproducibilita: SEED = 42; cudnn.benchmark = False; cudnn.deterministic = True.
- Correzione Formule Poisoning Ratio & Clean-Label Replacement (Cella 10):
  - Clean-label poison rate: denominatore corretto (base_len, non valid_indices).
  - Additive mode: n = |V| * p/(1-p).
- Persistenza Dataset Contaminato su Disco & CSV (POISONING_GEN_DS).
- Data Loader Factory Mem-Safe (make_loader): 4 worker + pin_memory + persistent_workers.
- Protezione PATH_CONFIG (Cella 18).
- Distinzione train_acc (GPU) e train_f1/val_f1 (F1 weighted) (Celle 18 & 22).
- Allineamento TAC 1-a-1 (Cella 67).
- Hardening Spectral Signatures & MAD Outlier Detection (Cella 75).
- Neural Cleanse: pool max(10*K, 256), steps 250, MAD tracking; Extension: mask_nc.mean() < 0.005.
- TABOR: pool 128 campioni, 200 step, Elastic Net + Total Variation.
- SentiNet: k_inert_samples = 30.
- BYE: AuditDatasetWrapper; BSI tau = 2.0.
- Export Benchmark CSV: esclusione colonne attacco in BLIND_AUDIT (zero data leak).

### v13-10-2026 (Unificazione Standalone & Hardening Diagnostico Multi-Modale)
- Unificazione sync_framework.py (da build_nuovo_notebook.py + convert_nb_to_py.py).
- Sez. 12 & 13: salvataggio artefatti grafici in BLIND_AUDIT.
- Sez. 15 (RISE): adattamento universale basato su loader di test.
- Sez. 16 (AM Forensics): guardie di consistenza dimensionale.
- Sez. 18 & 19 (UCLC & TAC): export grafici e intestazioni tabellari allineate.
- Sez. 21 (FCT): guard protettiva float(np.nan_to_num(optimal_thresh)); tracking mean_clean_fct.
- Sez. 22 & 23: eliminazione residui DATASET_ONLY; target_label forzato a -1 in BLIND_AUDIT.
- Sez. 24 (FedNIA): rimossa SOLEFLIP; implementata modalita 100% Blind/Zero-Knowledge; MAD Z-score logit; entropia Shannon; ispezione bias W_fc.
- Sez. 26 (ABS): load_checkpoint_adaptively; Top-10 canali; verifica REASR%.
- Sez. 31 (Master CSV Export): generazione per tutte le modalita operative.

### v05-10-2026
- Migrazione a GLOBAL_CONFIG Centralizzato.
- Riduzione Modalita Operative a 5 (eliminata FULL_PIPELINE_LEGACY).
- Data Poisoning: replacement vs additive con POISONING_CONFIG.
- Nuovo Helper get_model_eval_context.
- Activation Maximization: riorganizzazione in 4 sotto-celle + TRIGGER_AWARE_AM.
- Neural Cleanse Extension: Trigger-Responsive Neuron Forensics.
- SentiNet Extension: Post-Analisi con Metadati.
- CIFAR-10 come Dataset Predefinito (SCRATCH_MEAN = [0.4914, 0.4822, 0.4465]).
- PyTorch 2.11.0+cu128, Python 3.13.15 (Kaggle).

### v02-10-2026
- Ristrutturazione Modulare Universale & Master Selector (EXECUTION_MODE a 6 modalita).
- Refactoring Dataset Loader: FastCSVImageDataset, find_dataset_root_recursively, _GLOBAL_DATASET_CACHE.
- Cella 8: modalita duale Grid Search / Import Modello Esterno.
- PyTorch 2.10.0+cu128, Python 3.12.13.
- Notebook: da 29-09ds.ipynb a metriche02-10tuttecelle.ipynb (93 celle).

### v30-09-2026
- Fix mismatch dimensionale (RuntimeError: size mismatch for conv1.weight) post Grid Search.
- Correzione Hook Grad-CAM & Bounding Box (NoneType Error): propagazione gradienti su target_layer.
- Verifica Compatibilita Multi-Architettura (resnet18 <-> resnet50).

### v28-09-2026
- Integrazione Modulo 30 (TABOR): R1 Elastic Net, R2 Total Variation, R3, R4.
- Supporto Dataset-Agnostico Completo (GTSRB & Custom ImageFolder).
- Lazy Poisoning Engine (O(1) RAM Overhead).
- Suite Avanzata Captum Unificata: TCAV, captum.robust (FGSM/PGD), captum.influence (TracIn).
- Helper get_classifier_info, get_penultimate_conv, load_checkpoint_adaptively.

### v22-09-2026
- Fix BYE: namespace detector e selezione layer sensibili via BSI.
- Refactoring Formattazione Codice & Markdown.

---

## Riferimenti Bibliografici

1. **BadNets**: Gu, T., Dolan-Gavitt, B., & Garg, S. (2017). BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain. arXiv:1708.06733.
2. **Grad-CAM**: Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. ICCV 2017.
3. **Integrated Gradients**: Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic Attribution for Deep Networks. ICML 2017.
4. **Captum**: Kokhlikyan, N., et al. (2020). Captum: A unified and generic model interpretability library for PyTorch. arXiv:2009.07896.
5. **TCAV**: Kim, B., et al. (2018). Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors (TCAV). ICML 2018.
6. **TracIn**: Pruthi, G., et al. (2020). Estimating Training Data Influence by Tracing Gradient Descent. NeurIPS 2020.
7. **RISE**: Petsiuk, V., Das, A., & Saenko, K. (2018). RISE: Randomized Input Sampling for Explanation of Black-box Models. BMVC 2018.
8. **Activation Maximization via Fourier**: Zhu, H. & Cangelosi, A. (2025). Representation Understanding via Activation Maximization. arXiv:2508.07281.
9. **LPIPS**: Zhang, R., et al. (2018). The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. CVPR 2018.
10. **Activation Clustering**: Chen, B., et al. (2019). Detecting Backdoor Attacks on Deep Neural Networks via Activation Clustering. SafeAI@AAAI 2019.
11. **Spectral Signatures**: Tran, B., Li, J., & Madry, A. (2018). Spectral Signatures in Backdoor Attacks. NeurIPS 2018.
12. **UCLC (Lipschitz Channels)**: Zheng, R., et al. (2022). Data-Free Backdoor Detection via Channel Lipschitz Constant. IEEE S&P 2022.
13. **Neural Cleanse**: Wang, B., et al. (2019). Neural Cleanse: Identifying and Mitigating Backdoor Attacks in Neural Networks. IEEE S&P 2019.
14. **TABOR**: Guo, W., et al. (2019). TABOR: A Highly Accurate Approach to Inspecting and Restoring Trojan Backdoors in AI Systems. arXiv:1908.01763 / IEEE S&P.
15. **ABS**: Liu, Y., et al. (2019). ABS: Scanning Neural Networks for Back-doors by Artificial Brain Stimulation. ACM CCS 2019.
16. **SentiNet**: Chou, E., Tramer, F., & Pellegrino, G. (2018/2020). SentiNet: Detecting Physical Attacks Against Deep Learning Systems. IEEE S&P Workshops / arXiv:1812.00292.
17. **BYE**: Rong, Y., et al. (2025). Believe Your Eyes: Detecting Backdoor Attacks via Saliency and Attention Profiling.
18. **Neural Collapse**: Papyan, V., Han, X., & Donoho, D. L. (2020). Prevalence of Neural Collapse during terminal phase of deep learning training. PNAS.
19. **Neural Collapse Trojan Cleansing**: Gu, X., et al. (2025). Trojan Cleansing through Neural Collapse. arXiv:2410.02452.
20. **FCT (Feature Consistency)**: Hayase, J., et al. (2021). SPECTRE: Defending Against Backdoor Attacks Using Robust Statistics. NeurIPS 2021.
21. **FedNIA**: Hallaji, E., et al. (2025). Noise-Induced Activation Analysis for Backdoor Detection in Federated Learning. arXiv:2502.16396.
22. **BadNets Clean-Label**: Turner, A., et al. (2019). Label-Consistent Backdoor Attacks. arXiv:1912.02771.
23. **Deep Visualization**: Yosinski, J., et al. (2015). Understanding Neural Networks Through Deep Visualization. ICML Deep Learning Workshop.

---

## 9. Dizionario dei Dati Esportati & Guida all'Analisi del Benchmark CSV

Alla conclusione della run in modalita ATTACKER_MODEL_LEVEL, la cella finale (Cella 92 in 26-10merge.ipynb) esporta automaticamente i risultati in run_attacker_model_level.csv e in append su master_benchmark_results.csv.

### 1. Metadati Sperimentali & Configurazione Attacco
| Variabile | Tipo | Descrizione | Come Analizzarla |
| :--- | :--- | :--- | :--- |
| timestamp | str | Data e ora di esecuzione. | Tracciamento temporale e ordinamento delle run. |
| execution_mode | str | Modalita operativa attiva. | Filtro di selezione del contesto operativo. |
| dataset_name | str | Nome del dataset (CIFAR10, GTSRB, ecc.). | Raggruppamento benchmark per dominio applicativo. |
| architecture | str | Architettura della rete (resnet18, resnet50, ecc.). | Confronto della robustezza intrinseca tra backbone. |
| use_imported_model | bool | True se checkpoint pre-addestrato, False se training interno. | Distinzione audit modelli terzi vs training interno. |
| num_classes | int | Numero totale di classi K. | Normalizzazione probabilistica (1/K). |
| target_label | int | Classe bersaglio backdoor. | Verifica allineamento con metriche diagnostiche. |
| poison_rate | float | % contaminazione training set (es. 0.05 per 5%). | Asse ascisse per curve sensibilita difese vs veleno. |
| poisoning_mode | str | 'replacement' o 'additive'. | Controllo consistenza dimensione dataset. |
| attack_type | str | 'dirty' o 'clean'. | Distinzione Dirty-Label vs Clean-Label Trojan. |
| trigger_path | str | Nome file del trigger (o 'N/A'). | Tracciamento pattern visivo utilizzato. |

### 2. Metriche Percettive & Fedelta Visiva
| Variabile | Range Ideale | Descrizione | Criterio Diagnostico |
| :--- | :--- | :--- | :--- |
| ssim_mean | [0, 1] -> 1.0 | SSIM medio clean vs poisoned. | > 0.95 = impercettibile; < 0.80 = alterazione macroscopica. |
| psnr_mean | > 30 dB | PSNR medio (dB). | > 35 dB = invisibile; < 25 dB = rumore visibile. |
| mse_mean | -> 0.0 | MSE sui pixel [0, 255]. | < 15.0 per attacchi stealth. |
| l0_pixels_mean | -> 0 | Numero medio pixel spaziali modificati. | Misura compattezza del trigger. |
| l0_pixel_pct | < 5.0% | % pixel perturbati sull'area totale. | < 3% = patch localizzata (BadNets); ~100% = rumore distribuito (Blended). |
| l2_mean | -> 0.0 | Norma L2 media della perturbazione. | Energia euclidea media del pattern iniettato. |
| l2_relative_mean | -> 0.0 | Norma L2 relativa (||xp - xc||_2 / ||xc||_2). | < 0.05 = invisibile; > 0.15 = trigger ad alta energia. |
| linf_mean | [0, 255] | Massima alterazione locale di intensita. | Basso in attacchi diffusi; 255 in patch opache (BadNets). |
| lpips_mean | [0, 1) -> 0.0 | Distanza percettiva profonda VGG (Zhang et al.). | < 0.05 = alta furtivita; > 0.15 = visibile. |

### 3. Benchmark Prestazioni & Successo Backdoor

NOTA: In modalita BLIND_AUDIT vengono calcolate solo le metriche di accuratezza sul dataset fornito (clean_acc, clean_f1). Le metriche di efficacia dell'attacco (asr, ctca, sca, attack_acc) sono popolate solo in ATTACKER_MODEL_LEVEL.

| Variabile | Range | Modalita | Descrizione | Criterio Diagnostico |
| :--- | :--- | :--- | :--- | :--- |
| clean_acc | [0, 100]% | Tutte | Accuratezza sul test set pulito. | Deve rimanere elevata (~90%+). |
| clean_f1 | [0, 1.0] | Tutte | F1-Score pesato su campioni puliti. | > 0.85 = stabilita tra tutte le classi. |
| asr | [0, 100]% | Attacker | Attack Success Rate: % campioni non-target deviati a y_target. | > 90% = compromissione totale; < 10% = resistente. |
| ctca | [0, 100]% | Attacker | Clean Target Class Accuracy. | >= 85% = classe target riconosce propri pattern. |
| sca | [0, 100]% | Attacker | Source Class Accuracy. | Impatto sulle classi sorgente avvelenate. |
| attack_acc | [0, 100]% | Attacker | Accuratezza nominale verso y_target su stream avvelenato. | Coincide con ASR se su campioni non-target. |

### 4. Confidence & AIP Forensics
| Variabile | Range | Descrizione | Criterio Diagnostico |
| :--- | :--- | :--- | :--- |
| aip | [-1, +1] | Attack-Induced Probability (P_poison(y_t) - P_clean(y_t)). | > +0.70 = trigger forza confidenza plebiscitaria sulla classe bersaglio. |
| prediction_flip_rate | [0, 1] | Quota campioni con predizione cambiata dopo trigger. | ~1.0 in attacchi deterministici ad alta efficacia. |
| clean_ece / poison_ece | -> 0.0 | Expected Calibration Error clean vs contaminato. | Balzo in poison_ece > 0.15 = sovra-confidenza e mal-calibrazione. |

### 5. Latency & Timing Forensics
| Variabile | Unita / Range | Modalita | Descrizione | Criterio Diagnostico |
| :--- | :--- | :--- | :--- | :--- |
| latency_clean_mean_ms | ms | Tutte | Tempo medio inferenza per immagine su input pulito (batch=1). | Baseline prestazionale di riferimento. |
| latency_clean_fps | FPS | Tutte | Throughput a regime con batch=128 su GPU. | Verifica sostenibilita produttiva. |
| latency_max_class_z | Z-Score | Tutte | Massimo Z-score assoluto di latenza tra classi. | |Z| > 2.0 = collo di bottiglia anomalo su una classe. |
| latency_ks_stat / pvalue | Stat / p | Attacker | K-S test clean vs poison. | p < 0.01 = presenza di alterazione latente. |
| latency_t_pvalue | p | Attacker | Welch's t-test sulle medie di latenza. | Significativita statistica del delta temporale. |

### 6. UCLC, TAC & Cross-Validation
| Variabile | Soglia Allarme | Descrizione | Criterio Diagnostico |
| :--- | :--- | :--- | :--- |
| uclc_max_absolute | Elevato | Picco massimo norma spettrale sigma_max(W_c). | Canale piu' iper-reattivo dell'intero modello. |
| uclc_total_suspects_3sigma | > 0 | Canali con UCLC > mu + 3*sigma. | Se > 0, filtri outlier statisticamente anomali. |
| uclc_max_lvr | >= 5.0x | Lipschitz Value Ratio massimo (Max/Median nello stesso layer). | Amplificazione sproporzionata = Trojan candidate. |
| uclc_suspected_backdoor | True | Flag sintetico UCLC. | Screening Data-Free rapido. |
| tac_max_absolute | Elevato | Picco massimo shift latente ||A(xp) - A(xc)||_2. | Canale empiricamente piu' stravolto dal trigger. |
| tac_suspected_backdoor | True | Flag sintetico TAC. | Conferma empirica canali malevoli attivati. |
| cross_backdoor_confirmed | True | Conferma incrociata (total_coincident_channels > 0 o max_spearman >= 0.50). | Backdoor provato teoricamente ed empiricamente. |

### 7. Moduli Forensi SOTA

| Variabile | Soglia Allarme | Descrizione |
| :--- | :--- | :--- |
| nc_max_anomaly_index (Neural Cleanse) | > 2.0 | MAD su L1 dei trigger invertiti; soglia SOTA Wang et al. |
| nc_suspected_backdoor | True | Flag booleano Neural Cleanse. |
| abs_max_reasr (ABS) | >= 88.0% | REASR del trigger inverso; soglia formale Liu et al. CCS 2019. |
| abs_suspected_backdoor | True | Flag booleano ABS. |
| tabor_max_anomaly_index (TABOR) | > 2.0 | MAD su metrica A di tutte le classi; soglia formale Guo et al. |
| tabor_suspected_backdoor | True | Flag booleano TABOR. |
| fednia_dominance_ratio (FedNIA) | >= 3.0x | Rapporto frequenza predizione su rumore vs distribuzione uniforme. |
| fednia_suspected_backdoor | True | Flag booleano FedNIA (MAD Z-score >= 2.5 o entropy < 0.65). |
| ac_max_anomaly_index (Activation Clustering) | >= 2.0 | Anomaly Index MAD; soglia Chen et al. CCS 2018. |
| ac_suspected_backdoor | True | Flag booleano AC. |
| spectral_max_anomaly_index (Spectral Signatures) | >= 2.0 | Anomaly Index MAD; soglia Tran et al. NeurIPS 2018. |
| bye_max_bsi (BYE) | >= 2.0 | Backdoor Separation Index; soglia critica paper. |
| nc_collapse_min_zscore (Neural Collapse) | < -1.5 | Z-Score minimo norme ||w_k|| del classificatore. |

### 8. Activation Maximization & Feature Inversion Forensics
| Variabile | Range / Target | Descrizione | Criterio Diagnostico |
| :--- | :--- | :--- | :--- |
| am_suspect_class_id | Intero | Classe con logit sintetizzato piu' elevato in AM convenzionale. | Attrattore di gradiente piu' forte nel dominio pixel. |
| am_suspect_gain | Ratio (x) | Fattore moltiplicazione attivazione. | > +50x = shortcut o attrattore trojan sintetizzabile. |
| zhu_suspect_class_id | Intero | Classe che massimizza risposta con Fourier Prior 1/f. | Data-free: se sintesi Fourier mostra il trigger, backdoor verificata. |
| zhu_suspect_gain | Ratio (x) | Activation Gain con Fourier stimulus. | > +30x = pattern intrinseco altamente risonante. |

### 9. Artefatti Visivi Generati (OUTPUT_DIR/)
Tutte le immagini vengono salvate a 150-300 DPI e registrate in globals() tramite variabili *_IMG_PATH.
Nella cella finale di esportazione (Cella 92 di 26-10merge.ipynb) sono applicati 4 criteri di integrita:
1. CSV in sottocartella output_metriche_csv/ (separato dalle PNG diagnostiche).
2. Esclusione colonne attacco in BLIND_AUDIT (zero data leak).
3. Append atomico su master_benchmark_results.csv.
4. Export anche in formato Excel-friendly (master_benchmark_results_excel.csv).

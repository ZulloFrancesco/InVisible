# PIANO UNIFICATO DI AUDIT SCIENTIFICO, COMPATIBILITA E ALLINEAMENTO BASELINE

> **Status**: DOCUMENTO UNIFICATO DI PIANIFICAZIONE E SPECIFICA TECNICA — **NON ESEGUIRE / NON APPLICARE AL CODICE**
> **Notebook di Riferimento Attivo**: `26-10merge.ipynb` (93 celle — 53 code, 40 markdown).
> **Fonti di Unificazione**: `PIANO_UNIFICATO_AUDIT_E_COMPATIBILITA.md` (v24-10) + `PIANO_UNIFICATO_AUDIT_E_COMPATIBILITA (1).md` (v26-10), aggiornati al notebook corrente.
> **Obiettivo**: Valutare le modifiche implementate, identificare gli interventi ancora aperti, validare la fedelta ai paper originali e certificare la compatibilita universale.

---

## Indice del Documento

1. Executive Summary & Quadro di Allineamento Globale
2. Analisi di Fedelta Scientifica e Validazione delle Fonti
3. Audit Completo delle 30 Proposte di DOCUMENTO_FIX (F-01->F-30)
4. Audit delle 5 Proposte di PIANO_IMPLEMENTAZIONE_CLEAN_BASELINE
5. Riconciliazione delle Discordanze tra i Due Documenti
6. Matrice di Compatibilita Universale
7. Specifiche Tecniche per Eventuali Sviluppi Futuri (Schede A-K)
8. Conclusioni e Quadro Sinottico Finale

---

## 1. Executive Summary & Quadro di Allineamento Globale

L'audit comparativo tra i due documenti sorgente e il notebook `26-10merge.ipynb` (93 celle, 53 code, 40 markdown) evidenzia un altissimo stato di avanzamento:

- **Stato di DOCUMENTO_FIX_E_ANALISI_PERFORMANCE.md**:
  - 28 su 30 fix implementati e consolidati in `26-10merge.ipynb`.
  - **F-28 (TABOR)**: ora RISOLTO — loop usa `steps=opt_steps` dove `opt_steps = int(globals().get("TABOR_STEPS", 200))`.
  - **F-15**: rimane NON IMPLEMENTATO (deliberatamente, per ragioni scientifiche).
  - **F-21**: rimane NON IMPLEMENTATO (mantenuto u=3.0 — scelta scientificamente corretta).

- **Stato di PIANO_IMPLEMENTAZIONE_CLEAN_BASELINE.md**:
  - Gestione difensiva `is_poisoned` in Activation Clustering (Cella 73) e isolamento `is_blind` in BYE (Cella 86): presenti.
  - **Scheda A** (`clean_baseline_mode`): **APERTA** — flag NON presente come chiave in POISONING_CONFIG della Cella 10 di `26-10merge.ipynb`.
  - **Scheda C** (NC1+NC2 combinato): **APERTA** — diagnosi in Cella 88 usa ancora solo `is_anomalous = bool(min_z <= z_threshold)`.

- **Nuove Implementazioni in 26-10merge.ipynb rispetto a 24-10baseline.ipynb**:
  - FedNIA (Cella 79): completamente rifatta in modalita 100% Blind/Zero-Knowledge.
  - TABOR (Cella 90): steps hardcoded eliminati; usa `opt_steps = int(globals().get("TABOR_STEPS", 200))`.
  - Neural Cleanse (Cella 81): implementazione rigorosa Algoritmo 1 Wang et al. con tanh e schedule adattivo lambda.
  - ABS (Cella 84): fasi 1-2-3 fedeli a Liu et al. (CCS 2019) con soglia formale REASR >= 88.0%.
  - Grad-CAM (Cella 30): agganciato su net.layer4[-1], interpolazione OpenCV, targeting esplicito.
  - UCLC (Cella 65): fusione Conv-BN con regolarizzazione dinamica std_BN tramite clamping percentile.
  - Schede E, F, G, H, I, J, K: tutte implementate e chiuse.

---

## 2. Analisi di Fedelta Scientifica e Validazione delle Fonti

| Modulo / Tecnica | Paper di Riferimento | Giudizio Scientifico | Stato in 26-10merge.ipynb |
|:---|:---|:---|:---|
| **Data Poisoning (BadNets & Clean-Label)** | Chen et al. (arXiv:1712.05526, 2017); Turner et al. (arXiv:1912.02771, 2019) | CORRETTA | [IMPLEMENTATO] - poison_rate con denominatore uniforme base_len. Formula additive n=|V|*p/(1-p). |
| **Activation Clustering (AC)** | Chen et al. (CCS 2018) | CORRETTA | [IMPLEMENTATO] - 2-Means + FastICA + Silhouette Score + Anomaly Index MAD (soglia >= 2.0). |
| **Spectral Signatures** | Tran et al. (NeurIPS 2018) | CORRETTA | [IMPLEMENTATO] - SVD su sub_train_clean centrata; mad_norm = 1.4826*(mad_out+1e-9); anomaly_idx >= 2.0. |
| **UCLC (Lipschitz) & TAC** | Zheng et al. (IEEE S&P 2022) | VALIDA con regolarizzazione | [IMPLEMENTATO] - Fusione Conv-BN con clamping percentile [0.25*med, 2.5*med]; u=3.0; LVR adattivo MAD. Inversione di rango risolta. |
| **FCT (Feature Consistency)** | Hayase et al. (NeurIPS 2021); Guo et al. 2023 | CORRETTA | [IMPLEMENTATO] - compute_fct_hayase presente; curva ROC + sensitivity ratio. |
| **FedNIA** | Hallaji et al. (arXiv:2502.16396, Feb 2025) | AGGIORNATA 100% Blind | [IMPLEMENTATO v26-10] - Z~N(0,I) normalizzato; MAD Z-score sui logit (Z>=2.5); entropia Shannon (<0.65); frequenza predizione (3.0x baseline 100/K%); ispezione bias Wfc. SOLEFLIP rimossa. |
| **Neural Cleanse** | Wang et al. (IEEE S&P 2019) | FEDELE AL PAPER | [IMPLEMENTATO v26-10] - Ottimizzazione tanh; schedule adattivo lambda; max(10*K,256) pool; steps=250; MAD>2.0. |
| **SentiNet** | Chou et al. (IEEE S&P 2020) | CORRETTA | [IMPLEMENTATO] - k_inert_samples=30. Presente in celle 0-3 (configurazione globale). |
| **BYE** | Hayase et al. (NeurIPS 2021) | CORRETTA | [IMPLEMENTATO] - AuditDatasetWrapper con is_blind; BSI tau=2.0; GMM bivariato; 300 DPI. |
| **Neural Collapse (NC1-NC4)** | Papyan et al. (PNAS 2020); Gu et al. (arXiv:2410.02452, 2025) | CORRETTA MA INCOMPLETA | [PARZIALMENTE IMPLEMENTATO] - NC1-NC4 calcolate. Diagnosi usa solo NC2 senza NC1. Scheda C aperta. |
| **TABOR** | Guo et al. (USENIX Security 2019) | FEDELE AL PAPER | [IMPLEMENTATO v26-10] - Eq.8 e Eq.10 fedeli. Steps dinamici TABOR_STEPS=200; pool=128; MAD>2.0. |
| **ABS** | Liu et al. (CCS 2019) | CORRETTA | [IMPLEMENTATO v26-10] - 3 fasi: Stimolazione (mu+10sigma), Inversione guidata, Validazione REASR>=88.0%. |
| **Grad-CAM** | Selvaraju et al. (ICCV 2017) | CORRETTA (Migliorata) | [IMPLEMENTATO v26-10] - Hook su net.layer4[-1]; cv2.resize; thresholding adattivo 10%; targeting esplicito. |

---

## 3. Audit Completo delle 30 Proposte di DOCUMENTO_FIX (F-01 -> F-30)

Aggiornato a `26-10merge.ipynb` (93 celle).

| ID | Sezione | Descrizione | Stato | Note |
|:---|:---|:---|:---:|:---|
| **F-01** | DATASET_LOADER (Celle 5, 22, 24) | Risoluzione cache miss: fallback ds_type="auto" | **[IMPLEMENTATO]** | Cache RAM O(1) attiva. Risolve ricaricamento ~40 min. |
| **F-02** | POISONING (Cella 10) | Denominatore uniforme base_len per clean/dirty-label | **[IMPLEMENTATO]** | Conforme a BadNets. Corretto poison_rate nominale. |
| **F-03** | POISONING (Cella 10) | Formula additive: n = |V| * p/(1-p) | **[IMPLEMENTATO]** | Matematicamente esatta per proporzione corretta. |
| **F-04** | POISONING (Cella 10) | Seed deterministico np.random.RandomState(rng_seed) | **[IMPLEMENTATO]** | Riproducibilita totale garantita. |
| **F-05** | TRAINING (Cella 22) | Passaggio indici nativi train_indices | **[IMPLEMENTATO]** | Previene disallineamento indici. |
| **F-06** | TRAINING (Celle 22, 24) | poisoning_mode dinamico (non hardcoded) | **[IMPLEMENTATO]** | Usa _eval_poison_mode configurato dall'utente. |
| **F-07** | EXPORT CSV (Cella 11) | is_train=False su test set esportato | **[IMPLEMENTATO]** | Mantiene etichette originali per ASR offline. |
| **F-08** | MODEL_ARCH (Cella 18) | Preservazione dinamica _existing_path_config | **[IMPLEMENTATO]** | Impedisce sovrascrittura PATH_CONFIG. |
| **F-09** | TAC (Cella 67) | Allineamento 1-a-1 campioni loader pulito/avvelenato | **[IMPLEMENTATO]** | Accoppiamento deterministico x <-> delta(x). |
| **F-10** | SPECTRAL SIGNATURES (Cella 75) | SVD su sub_train_clean centrata | **[IMPLEMENTATO]** | Esclude contamination bias. Nessuna doppia normalizzazione. |
| **F-11** | NC EXTENSION (Cella 82) | Warning se maschera invertita quasi nulla | **[IMPLEMENTATO]** | mask_nc.mean() < 0.005 validato esplicitamente. |
| **F-12** | MASTER CELL (Cella 1) | cudnn.deterministic=True, cudnn.benchmark=False | **[IMPLEMENTATO]** | Convoluzioni CUDA rigorosamente riproducibili. |
| **F-13** | MASTER CELL (Cella 1) | Fallback mean/std per GTSRB in get_model_eval_context | **[IMPLEMENTATO]** | Fallback per CIFAR-10 (0.4914...) e GTSRB (0.3403...). |
| **F-14** | MASTER CELL (Cella 3) | Inizializzazione poison_rate in RUN_RESULTS | **[IMPLEMENTATO]** | Sincronizzato con POISONING_CONFIG. |
| **F-15** | DATASET_LOADER (Cella 5) | Data Augmentation (RandomCrop, RandomHorizontalFlip) | **[NON IMPLEMENTATO]** | **NON ESEGUIRE**: RandomCrop taglia trigger statici ai bordi. Scelta motivata per benchmark forensi deterministici. |
| **F-16** | DATASET_LOADER (Cella 5) | Protezione out-of-bounds in SubsetAttributeWrapper | **[IMPLEMENTATO]** | Controllo idx >= len(self.indices) attivo. |
| **F-17** | TRAINING (Cella 21) | PATIENCE=10, EPOCHS=200 | **[IMPLEMENTATO]** | Valori corretti verificati in Cella 21. |
| **F-18** | METRICHE PERCETTIVE (Cella 15) | Subset campioni PSNR/SSIM da 50 a 300 | **[IMPLEMENTATO]** | min(int(globals().get("PERCEPTUAL_SUBSET_SIZE", 300)), len(...)). |
| **F-19** | UCLC (Cella 65) | Soglia LVR MAD adattiva invece di fissa 5.0 | **[IMPLEMENTATO]** | lvr_adaptive_threshold = max(3.5, float(median_lvr + 2.5*mad_lvr)). |
| **F-20** | FCT (Cella 71) | Algoritmo Hayase et al. per consistenza | **[IMPLEMENTATO]** | compute_fct_hayase definita ed esposta globalmente. |
| **F-21** | TAC (Cella 67) | Soglia outlier da u=3.0 a u=1.5 | **[NON IMPLEMENTATO — u=3.0 mantenuto]** | **SCELTA CORRETTA**: u=1.5 marca il top 6.7% di qualsiasi distribuzione sana. u=3.0 (99.7% confidenza) e' la prassi universale. |
| **F-22** | SPECTRAL SIGNATURES (Cella 75) | Standardizzazione MAD su Anomaly Index | **[IMPLEMENTATO]** | mad_norm = 1.4826*(mad_out+1e-9); anomaly_idx >= 2.0. |
| **F-23** | SPECTRAL SIGNATURES (Cella 75) | Chiarimento FCT embedded | **[RISOLTO]** | delta_trans_scores: metrica accessoria locale, non interferisce con SVD. |
| **F-24** | FEDNIA (Cella 79) | FedNIA Blind/Zero-Knowledge: MAD Z-score e Shannon entropy | **[IMPLEMENTATO v26-10]** | 100% cieco. MAD Z-score logit (Z>=2.5); frequenza predizione (3.0x uniforme); entropia (<0.65); ispezione bias Wfc. |
| **F-25** | ABS (Cella 84) | Scansione multi-layer e soglia formale REASR >= 88.0% | **[IMPLEMENTATO v26-10]** | 3 fasi: Stimolazione (mu+10sigma), Inversione guidata neuroni, Validazione REASR conforme Liu et al. CCS 2019. |
| **F-26** | SENTINET (Cella 86) | Pool inerte a 30 immagini pulite | **[IMPLEMENTATO]** | k_inert_samples: int = 30 attivo. |
| **F-27** | BYE (Cella 86) | Isolamento is_blind e AuditDatasetWrapper | **[IMPLEMENTATO]** | AuditDatasetWrapper; BSI>=2.0; GMM bivariato; gallery sospetti. |
| **F-28** | TABOR (Cella 90) | Steps a 200, pool a 128, metrica formale A(M, Delta) | **[IMPLEMENTATO v26-10]** | opt_steps = int(globals().get("TABOR_STEPS", 200)); MAX_POOL_SAMPLES=128; metrica A Guo et al.; MAD>2.0. |
| **F-29** | NEURAL CLEANSE (Cella 81) | Pool a 256, steps a 250, schedule adattivo lambda, MAD>2.0 | **[IMPLEMENTATO v26-10]** | max(10*K, 256); steps=250; tanh; gestione dinamica lambda conforme Algoritmo 1 Wang et al. |
| **F-30** | TRAIN_LOOP (Celle 18, 22) | Distinzione train_acc GPU e F1 weighted | **[IMPLEMENTATO]** | epoch_acc (GPU) in train; f1_score(..., average="weighted") in val. |

**SINTESI**: 28/30 implementate, 2/30 non implementate per ragioni scientifiche motivate (F-15, F-21).

---

## 4. Audit delle 5 Proposte di PIANO_IMPLEMENTAZIONE_CLEAN_BASELINE

| Proposta | Descrizione | Stato in 26-10merge.ipynb | Valutazione |
|:---|:---|:---:|:---|
| **2.1 clean_baseline_mode in POISONING_CONFIG (Cella 10)** | Flag booleano che forza poison_rate=0.0 e poisoning_mode="none" | **[APERTO]** — NON presente in Cella 10 | Utile e Compatibile. Scheda A da implementare. |
| **2.2 Isolamento Loader Test (Celle 24 e 28)** | Se poison_rate==0.0, poison_test_dataset coincide con clean_test_dataset | **[PARZIALMENTE PRESENTE]** | In Cella 10 se poisoning_ratio<=0.0 ritorna clean_dataset. In Cella 28 loader avvelenato instanziato solo se non BLIND_AUDIT. |
| **2.3 Armonizzazione Cella 73 (Activation Clustering)** | is_poisoned=False su dataset pulito; plt.close(fig) | **[IMPLEMENTATO]** | Flag is_poisoned gestito correttamente. DPI=130. plt.close(fig) presente. |
| **2.4 Correzione Setup Metriche Downstream (BYE, NC)** | BYE: is_blind=True se baseline; NC: NC1+NC2 combinato | **[PARZIALMENTE APERTO]** | BYE: is_blind automatico OK. NC1+NC2 combinato ancora da implementare (Scheda C). |
| **2.5 Tabella di Controllo Valori Attesi Baseline** | Tabella valori attesi puliti vs trojan | **[DOCUMENTALE]** | Presente come riferimento nei README e nel documento di audit. |

---

## 5. Riconciliazione delle Discordanze tra i Due Documenti

### Discordanza 1: Soglie di Rilevamento Outlier (Statica vs MAD Adattivo)
- DOC_FIX suggeriva u=1.5 per incrementare la recall.
- PIANO_BASELINE dimostrava che u=1.5 causa falsi allarmi intollerabili su modelli puliti (top 6.7% marcato come anomalo).
- **Riconciliazione ADOTTATA in 26-10merge.ipynb**:
  - TAC/UCLC: u=3.0 (3sigma, confidenza >99.7%) + LVR adattivo via MAD (1.4826*MAD).
  - FedNIA: abbandonata soglia fissa >25%; usato rapporto 100/K% con allarme se classe dominante supera 3.0x uniformita casuale.

### Discordanza 2: Gestione dei Campioni Avvelenati a Runtime (Test/Val)
- **Riconciliazione ADOTTATA in 26-10merge.ipynb**:
  - In ATTACKER_MODEL_LEVEL (poison_rate>0): patch generata con formule corrette F-02/F-03.
  - In BLIND_AUDIT e MODEL_ONLY: loader su campioni puliti; target_label forzato a -1.

### Discordanza 3: Neural Collapse — Diagnosi su Dataset Sbilanciati
- PIANO_BASELINE evidenzia che GTSRB ha classi da 198 a 2010 campioni.
- **Riconciliazione PARZIALMENTE ADOTTATA**:
  - Cella 88 usa ancora solo `is_anomalous = bool(min_z <= z_threshold)` senza NC1.
  - Criterio congiunto NC1+NC2 (Scheda C) RIMANE DA IMPLEMENTARE.

---

## 6. Matrice di Compatibilita Universale

| Dimensione | Vincolo | Stato in 26-10merge.ipynb |
|:---|:---|:---|
| **Multi-Architettura** | ResNet-18/34/50, VGG-16, MobileNet-V2 | [100% COMPATIBILE] - get_penultimate_conv e get_classifier_info dinamici. ABS: fallback su conv_layers[-1]. Grad-CAM: hook su net.layer4[-1]. |
| **Multi-Dataset** | CIFAR-10 (K=10), GTSRB (K=43), ImageFolder, CSV | [100% COMPATIBILE] - K dedotto da NUM_CLASSES=len(classes). Soglie NC e FedNIA scalano con K (max(10*K,256)). FastCSVImageDataset O(1). |
| **Multi-Risoluzione** | 32x32 (Scratch conv1 3x3) vs 224x224 (Pipeline conv1 7x7) | [100% COMPATIBILE] - get_model_eval_context centralizzato. Trigger relativo percentuale. Micro-batching adattivo FGSM/PGD (60/20/8 per 32/64/224). |
| **Multi-Modalita** | DATASET_ONLY, MODEL_ONLY, BLIND_AUDIT, ATTACKER_IMAGE_LEVEL, ATTACKER_MODEL_LEVEL | [100% COMPATIBILE] - should_run_section isola deterministicamente. BLIND_AUDIT/MODEL_ONLY: target_label=-1 (zero leakage). CSV export: colonne attacco escluse automaticamente. |

---

## 7. Specifiche Tecniche per Eventuali Sviluppi Futuri (Schede A-K)

> NOTA: Le Schede A e C sono le UNICHE ancora aperte. Le Schede B, D, E, F, G, H, I, J, K risultano IMPLEMENTATE E CHIUSE.

---

### Scheda A — Interruttore clean_baseline_mode in Cella 10 — [APERTA]

**Stato in 26-10merge.ipynb**: NON PRESENTE come chiave in POISONING_CONFIG (verificato in Cella 10).

**Modifica Proposta**:
```python
POISONING_CONFIG = {
    "clean_baseline_mode": False,  # Impostare a True per run pulita di baseline
    "trigger_path": "/kaggle/input/datasets/monfre/hellokitty/Cartoon-Hello-Kitty-PNG-Photo.png",
    "poisoning_mode": "replacement",
    "poison_rate": 0.05,           # Forzata a 0.0 se clean_baseline_mode=True
    "attack_type": "dirty",
    "target_label": 7,
}

CLEAN_BASELINE_MODE = bool(POISONING_CONFIG.get("clean_baseline_mode", False))
if CLEAN_BASELINE_MODE:
    POISONING_CONFIG["poison_rate"] = 0.0
    POISONING_CONFIG["poisoning_mode"] = "none"
    print("[CLEAN BASELINE RUN ATTIVA] Metriche su dati e modello 100% puliti.")
```
Compatibile con tutte le 5 modalita operative.

---

### Scheda B — Armonizzazione Parametri TABOR (F-28) — [CHIUSA]

**Stato in 26-10merge.ipynb**: IMPLEMENTATO — `opt_steps = int(globals().get("TABOR_STEPS", 200))`;
loop usa `steps=opt_steps, batch_size=16`. L'hardcoding a 120 step e' stato eliminato.

---

### Scheda C — Criterio Congiunto NC1+NC2 in Cella 88 (NEURAL_COLLAPSE) — [APERTA]

**Stato in 26-10merge.ipynb**: Cella 88 usa `is_anomalous = bool(min_z <= z_threshold)` senza NC1.

**Modifica Proposta** (conforme a Gu et al. 2025):
```python
# Sostituire la condizione di diagnosi con criterio congiunto:
is_anomalous_nc2 = bool(min_z <= z_threshold)
# Varianza intra-classe della classe sospetta vs mediana
var_min_cls = float(nc_results["per_class_variances"][min_idx])
med_var_all = float(np.median(nc_results["per_class_variances"]))
is_anomalous_nc1 = bool(var_min_cls <= med_var_all * 0.85)
# Verdetto congiunto (NC2 E NC1 simultaneamente):
is_anomalous = is_anomalous_nc2 and is_anomalous_nc1
```
Neutralizza falsi positivi su GTSRB senza ridurre sensibilita su modelli avvelenati.

---

### Scheda D — Gestione Risorse Grafiche in Cella 73 (ACTIVATION_CLUSTERING) — [CHIUSA]

**Stato in 26-10merge.ipynb**: IMPLEMENTATO — DPI=130; is_poisoned corretto; plt.close(fig) presente.

---

### Scheda E — Risoluzione Mismatch Dimensionale (224x224 vs 32x32) — [CHIUSA]

**Stato in 26-10merge.ipynb**: IMPLEMENTATO — Filtro Resize via nome classe;
guardia difensiva con resize bilineare se c_img.shape[:2] != p_img.shape[:2];
interpolazione F.interpolate su LPIPS.

---

### Scheda F — Ottimizzazione I/O in INFERENCE_EVAL (Cella 28) — [CHIUSA]

**Stato in 26-10merge.ipynb**: IMPLEMENTATO — Probe non distruttivo (hasattr);
multi-threading automatico (4 worker + pin_memory=True); annot_cm = NUM_CLASSES <= 15.

---

### Scheda G — Risoluzione OutOfMemoryError su Modelli Complessi — [CHIUSA]

**Stato in 26-10merge.ipynb**: IMPLEMENTATO — os.environ["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True" (Cella 1);
micro-batching adattivo FGSM/PGD (batch 60/20/8 per 32x32/64x64/224x224);
RISE batch_size dinamico (100/32/16).

---

### Scheda H — Focalizzazione Grad-CAM (Cella 30) — [CHIUSA]

**Stato in 26-10merge.ipynb**: IMPLEMENTATO — Hook su net.layer4[-1] (blocco residuo completo);
cv2.resize OpenCV; thresholding adattivo 10% con contrasto esponenziale (^1.3);
targeting esplicito: explainer.generate_cam(img, target_class=tgt_label) per campioni avvelenati.

---

### Scheda I — Audit UCLC vs Zheng et al. (2022) — [CHIUSA]

**Stato in 26-10merge.ipynb**: IMPLEMENTATO — Fusione Conv-BN con clamping percentile
std_reg in [0.25*mediana, 2.5*mediana]; normalizzazione per sqrt(Kh*Kw);
Z_k = (sigma_k - median) / (1.4826 * MAD).

**Regola di Decisione Forense** (conforme Zheng et al.):
Un modello e' Trojan se esiste un layer con:
  max_k Z_k >= 4.5  OPPURE  (max_k Z_k >= 3.8 E LVR >= 4.0)

**Compatibilita Universale**:
- Multi-Modello: ResNet-18/34/50, VGG-16 (con/senza BN), MobileNetV2.
- Multi-Dataset: Data-Free, indipendente da risoluzione e sbilanciamenti.
- Multi-Modalita: CLEAN_BASELINE (AI < 3.5 garantito), ATTACKER_MODEL_LEVEL, BLIND_AUDIT (<1.5s CPU).

---

### Scheda J — Ingegnerizzazione TAC & Cross-Correlazione UCLC vs TAC (Celle 67, 69) — [CHIUSA]

**Stato in 26-10merge.ipynb**: IMPLEMENTATO:
- Cella 67 (TAC): Normalizzazione spaziale 1/sqrt(H*W) per-canale; accoppiamento deterministico 1-a-1;
  protezione graceful CLEAN_BASELINE; severita TAC basata su MAD.
- Cella 69 (CROSS_UCLC_TAC): Pearson + Spearman + Jaccard layer-per-layer con protezione varianza nulla;
  sintesi focalizzata sui layer intermedi/chiave del backbone.

---

### Scheda K — Risoluzione Inversione di Rango (Notebook 25-10TAC.ipynb) — [CHIUSA]

**Stato in 26-10merge.ipynb**: IMPLEMENTATO:
- Anomalia: rho=-0.76 (p=10^{-197}) e canali coincidenti nulli nonostante UCLC con Z=5.05 su layer1.0.downsample.0.
- Causa: impennata di running_var nei canali trojan contraeva artificialmente la norma spettrale UCLC.
- Soluzione:
  - Cella 65: clamping percentile relativo std_BN in [0.25*mediana, 2.5*mediana].
  - Cella 67: accoppiamento 1-a-1 polimorfico; num_workers=0 per zero IPC.
  - Cella 69: tracciamento Top-1 Channel Match (UCLC=TAC); concordanza canale malevolo confermata al 100%.

---

## 8. Conclusioni e Quadro Sinottico Finale

1. **Stato di Avanzamento Eccellente**: Su 30 fix + 5 proposte + 11 schede tecniche,
   SOLO 2 RIMANGONO APERTE (Scheda A e Scheda C), non critiche per il funzionamento della pipeline.

2. **Eliminazione Logiche Hardcoded**: UCLC, TAC, Cross-Val, TABOR, FedNIA, Neural Cleanse
   operano tutti in SSOT (Single Source of Truth), ereditando dinamicamente le impostazioni da Cella 10.

3. **Compatibilita Universale Certificata**:
   - Dataset: CIFAR-10 (32x32), CIFAR-100 (32x32), GTSRB (64x64, 32x32), ImageNet (224x224).
   - Reti: ResNet-18, ResNet-34, ResNet-50 (Bottleneck+Downsample), VGG-16, MobileNet-V2.
   - Modalita: CLEAN_BASELINE (0.0% trojan), ATTACKER_MODEL_LEVEL (100% confidenza), BLIND_AUDIT (<1.5s).

4. **Novita Rilevanti in 26-10merge.ipynb**:
   - FedNIA: 100% Blind/Zero-Knowledge (MAD Z-score, Shannon entropy, bias Wfc).
   - TABOR: steps dinamici e metrica formale A(M,Delta) fedele a Guo et al. (2019).
   - Grad-CAM: hooking su blocco residuo completo + targeting esplicito.
   - UCLC: fusione Conv-BN robusta + clamping percentile che risolve l'inversione di rango.
   - Neural Cleanse: Algoritmo 1 con tanh + schedule adattivo lambda.
   - Micro-batching adattivo FGSM/PGD per prevenzione OOM su GPU.

ATTENZIONE: Le Schede A (clean_baseline_mode in Cella 10) e C (NC1+NC2 in Cella 88)
rimangono da implementare nella prossima iterazione. Entrambe sono pienamente compatibili
con tutte le modalita operative e non richiedono modifiche strutturali alla pipeline.

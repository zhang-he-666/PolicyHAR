# PolicyHAR: Evidence-Grounded Closed-Loop Probing for Training-Free Human Activity Recognition

**PolicyHAR** is a training-free, closed-loop probing policy framework for wearable IMU Human Activity Recognition (HAR). Offline, PolicyHAR applies Pooled-SD and Fisher-weighted statistical profiling across sensor placements to distill source-domain knowledge into concise textual Task Guidance ($K_\tau$) and placement-weighted reference evidence ($\mathcal{E}_\tau$). Online, a frozen LLM executes a three-stage closed-loop policy—coarse evidence pruning, fine-grained reasoning with Fast-Path early exit, and targeted physical probing—to handle unseen subjects, unseen datasets, unseen sensor placements, and open-vocabulary benchmarks (AnyMo-Bench) without parameter updates.

---

## Repository Structure

```text
.
├── experiments/
│   ├── run_fast_har.py          # Main runner (Cross-Subject / Cross-Dataset / Cross-Position)
│   └── configs/
│       ├── fast/                # 28 main benchmark configurations
│       └── zara_protocol/       # ZARA-aligned cross-dataset configurations
├── runtime/                     # PolicyHAR engine (zara_policy.py, multi_position.py, usage.py)
├── agents/                      # OpenAI-compatible LLM client and deterministic replay cache
├── data/                        # Dataset adapters and cross-dataset / cross-position loaders
├── features/                    # Physical feature registry and vectorized batch extraction
├── mining/                      # Leave-one-subject-out pairwise discriminative feature mining (K2)
├── representation/              # Frozen Mantis-8M time-series encoder
├── retrieval/                   # FAISS cosine similarity retrieval bank
├── signal_processing/           # Physical windowing and resampling specification
├── Zero/                        # AnyMo-Bench evaluation and AnyMo Table 2 fair comparison suite
├── ablations/                   # 6 core component ablation scripts
├── baselines/                   # Local & LLM baseline runners (kNN, Linear, RF, A&D, UniMTS, HARGPT, RAG-HAR)
├── efficent/                    # Cost-accuracy Pareto frontier and Fast-Path / Prefix Cache analysis
└── tests/                       # Unit tests
```

---

## 1. Installation

Python 3.10+ is recommended:

```bash
pip install -r requirements.txt
```

### Frozen Pretrained Encoder (Mantis-8M)

Feature and representation extraction uses the frozen `paris-noah/Mantis-8M` checkpoint (revision `bc7d5ab40c02133386a28e2c127f35c17c86901d`). On first run, if the model weights are not yet cached locally, temporarily disable offline mode to download them from Hugging Face:

```powershell
$env:HF_HUB_OFFLINE = "0"
$env:TRANSFORMERS_OFFLINE = "0"
```

### Datasets & Precomputed Feature Caches (Recommended)

1. **Raw Datasets**: The default configs set `"data_root": "../../../../data"`. Place the public datasets (UCI-HAR, MHEALTH, PAMAP2, USC-HAD, DSADS, WISDM, Shoaib, Opportunity) under that directory following each adapter's layout, or update `data_root` in the config files.
2. **Precomputed Caches** (skips raw windowing, physical feature extraction, Mantis-8M encoding, and K2 mining):
   - Extract the downloaded main benchmark cache archive to a local directory (e.g., `./feature_cache`) and set:
     ```powershell
     $env:HAR_FEATURE_CACHE = "feature_cache"
     ```
   - Extract the downloaded AnyMo-Bench cache archive into `Zero/cache/` (or set `$env:ZERO_FEATURE_CACHE = "<cache_path>"`).
   - With caches in place, every experiment loads precomputed features, embeddings, and K2 tables in ~1 second and starts LLM inference immediately.

---

## 2. LLM API Configuration & Connectivity Check

PolicyHAR works with any OpenAI-compatible chat completions endpoint (e.g., AIHubMix, OpenAI, DeepSeek).

### Environment Variables (PowerShell)

```powershell
$env:LLM_API_KEY     = "YOUR_API_KEY"
$env:LLM_BASE_URL    = "https://aihubmix.com/v1"
$env:LLM_MODEL       = "gemini-3.5-flash-lite"   # Match the exact model ID on your provider
# Optional: start with lower concurrency on proxy endpoints to avoid HTTP 429 rate limits, then raise back to 28
$env:HAR_LLM_WORKERS = "28"
```

> On Linux/macOS, use `export LLM_API_KEY="YOUR_API_KEY"` etc. Never commit real API keys to version control.

### API Connectivity Self-Check (Stage 1 + Stage 2)

```powershell
@'
import os, httpx
from agents.llm_client import DeepSeekClient, Message, role_client

c = DeepSeekClient()
print("Testing model:", c.model, "->", c.base_url)
try:
    print("Stage1(agent6):", role_client(c, "agent6").generate([Message("user", 'Return JSON {"ok": true}')], json_mode=True))
    print("Stage2(agent7):", role_client(c, "agent7").generate([Message("user", 'Return JSON {"ok": true}')], json_mode=True))
    print("OK! response_model:", c.last_response_model, "usage:", c.last_usage)
except Exception as e:
    print("Client failed:", e)
    r = httpx.post(
        c.base_url,
        headers={"Authorization": "Bearer " + c.api_key, "Content-Type": "application/json"},
        json={"model": c.model, "messages": [{"role": "user", "content": 'Return JSON {"ok": true}'}], "response_format": {"type": "json_object"}},
        timeout=30,
    )
    print("Raw HTTP", r.status_code, r.text[:500])
'@ | python -
```

---

## 3. Cross-Subject Evaluation

Evaluate across 8 public wearable HAR benchmarks:

```bash
# UCI-HAR
python -m experiments.run_fast_har experiments/configs/fast/ucihar_cross_person.json --out ccfa-workfiles/fast-ucihar-max

# MHEALTH
python -m experiments.run_fast_har experiments/configs/fast/mhealth_cross_person.json --out ccfa-workfiles/runs/mhealth_zara_aligned

# PAMAP2
python -m experiments.run_fast_har experiments/configs/fast/pamap2_cross_person.json --out ccfa-workfiles/runs/pamap2_zara_aligned

# USC-HAD
python -m experiments.run_fast_har experiments/configs/fast/uschad_cross_person.json --out ccfa-workfiles/runs/zara-aligned-uschad

# DSADS
python -m experiments.run_fast_har experiments/configs/fast/dsads_cross_person.json --out ccfa-workfiles/runs/zara-aligned-dsads

# WISDM
python -m experiments.run_fast_har experiments/configs/fast/wisdm_cross_person.json --out ccfa-workfiles/runs/zara-aligned-wisdm

# Shoaib (7 classes, 5 body positions, 140 test queries)
python -m experiments.run_fast_har experiments/configs/fast/shoaib_cross_person.json --out ccfa-workfiles/runs/zara-aligned-shoaib

# Opportunity Locomotion (4 classes, 5 body positions, 160 test queries)
python -m experiments.run_fast_har experiments/configs/fast/opportunity_locomotion_cross_person.json --out ccfa-workfiles/runs/fast-opp-loco-max
```

---

## 4. Cross-Dataset Transfer Evaluation

### A. ZARA-Aligned Protocol (`knowledge_only`, default)

```bash
python -m experiments.run_fast_har experiments/configs/fast/ucihar_to_uschad.json --out ccfa-workfiles/runs/cd-uci2usc-ko
python -m experiments.run_fast_har experiments/configs/fast/uschad_to_ucihar.json --out ccfa-workfiles/runs/cd-usc2uci-ko
python -m experiments.run_fast_har experiments/configs/fast/pamap2_to_wisdm.json --out ccfa-workfiles/runs/cd-p2w-ko
python -m experiments.run_fast_har experiments/configs/fast/wisdm_to_pamap2.json --out ccfa-workfiles/runs/cd-w2p-ko
python -m experiments.run_fast_har experiments/configs/fast/mhealth_to_wisdm.json --out ccfa-workfiles/runs/cd-m2w-ko
python -m experiments.run_fast_har experiments/configs/fast/wisdm_to_mhealth.json --out ccfa-workfiles/runs/cd-w2m-ko
python -m experiments.run_fast_har experiments/configs/fast/pamap2_to_mhealth.json --out ccfa-workfiles/runs/cd-p2m-ko
python -m experiments.run_fast_har experiments/configs/fast/mhealth_to_pamap2.json --out ccfa-workfiles/runs/cd-m2p-ko
```

### B. Strict Zero-Shot Source-Only Transfer (`source_only`)

Append `--transfer-mode source_only` to any cross-dataset config to run strict zero-shot transfer with zero target-domain reference samples:

```bash
python -m experiments.run_fast_har experiments/configs/fast/pamap2_to_mhealth.json --transfer-mode source_only --out ccfa-workfiles/runs/cd-p2m-zero
```

---

## 5. Cross-Position Transfer Evaluation

### A. Default Transfer Protocol (`knowledge_only`)

#### 1. PAMAP2 (3-Fold Leave-One-Position-Out LOPO + 1-to-1)

```bash
python -m experiments.run_fast_har experiments/configs/fast/cp_pamap2_hand_chest_to_ankle.json --out ccfa-workfiles/runs/cp-pamap2-hc2a-ko
python -m experiments.run_fast_har experiments/configs/fast/cp_pamap2_hand_ankle_to_chest.json --out ccfa-workfiles/runs/cp-pamap2-ha2c-ko
python -m experiments.run_fast_har experiments/configs/fast/cp_pamap2_chest_ankle_to_hand.json --out ccfa-workfiles/runs/cp-pamap2-ca2h-ko
python -m experiments.run_fast_har experiments/configs/fast/cp_pamap2_hand_to_ankle.json --out ccfa-workfiles/runs/cp-pamap2-h2a-ko
```

#### 2. DSADS (LOPO + Mirror Symmetry + Torso-to-Leg)

```bash
python -m experiments.run_fast_har experiments/configs/fast/cp_dsads_4pos_to_rarm.json --out ccfa-workfiles/runs/cp-dsads-4to-rarm-ko
python -m experiments.run_fast_har experiments/configs/fast/cp_dsads_4pos_to_torso.json --out ccfa-workfiles/runs/cp-dsads-4to-torso-ko
python -m experiments.run_fast_har experiments/configs/fast/cp_dsads_rarm_to_larm.json --out ccfa-workfiles/runs/cp-dsads-ra2la-ko
python -m experiments.run_fast_har experiments/configs/fast/cp_dsads_torso_to_rleg.json --out ccfa-workfiles/runs/cp-dsads-t2rl-ko
```

#### 3. MHEALTH (Bidirectional 6-Axis Wrist <-> Ankle)

```bash
python -m experiments.run_fast_har experiments/configs/fast/cp_mhealth_wrist_to_ankle.json --out ccfa-workfiles/runs/cp-mhealth-w2a-ko
python -m experiments.run_fast_har experiments/configs/fast/cp_mhealth_ankle_to_wrist.json --out ccfa-workfiles/runs/cp-mhealth-a2w-ko
```

#### 4. WISDM (Watch <-> Pocket Phone, 5 Whole-Body Observable Activities)

```bash
python -m experiments.run_fast_har experiments/configs/fast/cp_wisdm_watch_to_phone.json --out ccfa-workfiles/runs/cp-wisdm-w2p-ko
python -m experiments.run_fast_har experiments/configs/fast/cp_wisdm_phone_to_watch.json --out ccfa-workfiles/runs/cp-wisdm-p2w-ko
```

### B. Strict Zero-Shot Cross-Position Transfer (`source_only`)

Append `--transfer-mode source_only` to any cross-position config (e.g., DSADS mirror zero-shot `right_arm -> left_arm` and PAMAP2 zero-shot LOPO):

```bash
python -m experiments.run_fast_har experiments/configs/fast/cp_dsads_rarm_to_larm.json --transfer-mode source_only --out ccfa-workfiles/runs/cp-dsads-ra2la-zero
python -m experiments.run_fast_har experiments/configs/fast/cp_pamap2_hand_chest_to_ankle.json --transfer-mode source_only --out ccfa-workfiles/runs/cp-pamap2-hc2a-zero
```

---

## 6. AnyMo-Bench & AnyMo Table 2 Fair Comparison

### 6.1 AnyMo-Bench Evaluation (Paper Table 11)

1. **Core50-USCD zero-API local baselines** (Mantis-8M + kNN / Linear / Physical Features + RF; automatically populates `Zero/cache/`):
   ```bash
   python -m Zero.run_anymo_bench Zero/configs/anymo_bench_core50_uscd.json --out Zero/outputs/anymo_core50_uscd --mode baselines
   ```
2. **Core50-USCD local baselines + multi-position LLM reasoning** (default 6 queries/class = 300 queries; configure LLM API variables from Section 2 first):
   ```bash
   python -m Zero.run_anymo_bench Zero/configs/anymo_bench_core50_uscd.json --out Zero/outputs/anymo_core50_uscd --mode both
   ```
3. **Core50-US and Fine150-USCD**:
   ```bash
   python -m Zero.run_anymo_bench Zero/configs/anymo_bench_core50_us.json --out Zero/outputs/anymo_core50_us --mode both
   python -m Zero.run_anymo_bench Zero/configs/anymo_bench_fine150_uscd.json --out Zero/outputs/anymo_fine150_uscd --mode baselines
   ```

### 6.2 AnyMo Paper Table 2 Fair Comparison (6 Overlapping Public Datasets)

1. **Audit existing runs against AnyMo Table 2** (stratified Tier 1 Strict Zero-Shot vs. Tier 2 Training-Free w/ Target Bank):
   ```bash
   python -m Zero.run_fair_comparison --action audit
   ```
2. **Run strict Zero-Shot (`source_only`, zero target-domain bank) cross-dataset transfers** (available tags: `uci2usc`, `usc2uci`, `p2w`, `w2p`, `m2p`, `m2w`):
   ```bash
   python -m Zero.run_fair_comparison --action run-source-only --tags uci2usc usc2uci p2w w2p
   ```
3. **(Optional) Evaluate external frozen embeddings via unified kNN / Linear Probe**:
   ```bash
   python -m Zero.run_fair_comparison --action eval-external-emb \
     --train-emb <train_emb.npy> --train-labels <train_labels.npy> \
     --test-emb <test_emb.npy> --test-labels <test_labels.npy> \
     --name AnyMo-Emb
   ```

---

## 7. Ablations, Baselines, Efficiency Analysis & Tests

- **Component Ablations** (see [ablations/README.md](ablations/README.md)):
  ```bash
  python -m ablations.run_ablation --base experiments/configs/fast/dsads_cross_person.json --out ccfa-workfiles/ablations/dsads
  ```
- **Zero-API Local Baselines (kNN / Linear / RF)**:
  ```bash
  python -m baselines.run_baselines --cache-root feature_cache --out ccfa-workfiles/baselines
  ```
- **Cost-Accuracy Pareto & Fast-Path / Prefix Cache Analysis** (see [efficent/README.md](efficent/README.md)):
  ```bash
  python -m efficent.analyze_pareto
  ```
- **Unit Tests**:
  ```bash
  pytest tests/
  ```

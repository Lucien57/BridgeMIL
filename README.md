<div align="center">
<h1>🌉 BridgeMIL</h1>
<h2>Decoupling Instance Representation Learning from Subject-Level Supervision for EEG Disease Diagnosis</h2>
</div>

This repository provides the official implementation of **BridgeMIL**, introduced in **“Rethinking EEG-Based Disease Diagnosis: Decoupling Instance Representation Learning from Subject-Level Supervision.”**

This public release starts from prepared EEG windows. Dataset-specific raw-data
preprocessing scripts and clinical recordings are not included.

## 📖 Why BridgeMIL?

Clinical EEG diagnosis ultimately requires **one prediction per subject**, but a recording is usually divided into hundreds or thousands of short windows. Conventional pipelines inherit the subject diagnosis for every window and train an instance classifier. This creates abundant supervision, but it also assumes that every segment is equally diagnostic—which is rarely realistic.

Multiple instance learning (MIL) corrects the supervision level by treating each subject as a bag of EEG windows. However, a typical EEG dataset contains **many instances but only tens of labeled subjects**, so end-to-end MIL must learn both the instance representation and the subject-level aggregator from very limited bag supervision.

<p align="center">
  <img src="figures/Figure 1.png" alt="Motivation for BridgeMIL" width="1050" />
</p>

BridgeMIL addresses both problems with a two-stage design:

- **Stage 1 — learn from abundant EEG windows without inherited diagnosis labels.** The encoder aligns temporally nearby windows and independently sampled sub-bags from the same subject. Invariance, variance, and covariance terms encourage consistent, non-collapsed, and non-redundant representations without negative pairs.
- **Stage 2 — reserve diagnosis labels for subject-level learning.** The pretrained encoder is transferred to an attention-based MIL model. An **instance-level feature-retention loss** anchors the fine-tuned encoder to its Stage-1 representation and limits destructive representation drift.

<p align="center">
  <img src="figures/Figure 2.png" alt="BridgeMIL framework" width="1250" />
</p>

In the experiments reported in the paper, BridgeMIL achieves the highest mean accuracy in **14 of 15 dataset–backbone settings** across three public EEG disease datasets and five representative encoders.

## ✨ Highlights

- **Subject-aligned supervision:** diagnosis labels are used only for subject-level aggregation and prediction in BridgeMIL.
- **Dual-scale positive construction:** nearby-window pairs capture local temporal consistency, while random within-subject sub-bags capture broader recording-level consistency.
- **No negative pairs in Stage 1:** variance and covariance regularization prevent collapse and reduce feature redundancy.
- **A controlled bridge between stages:** feature retention is applied at the **instance level only** during Stage 2.
- **Backbone-agnostic evaluation:** EEGNet, Conformer, LCADNet, DSAINet, and MTDNet are supported through configuration files.
- **Broad comparison:** the repository includes majority voting, four end-to-end MIL methods, and two alternative two-stage pretraining strategies.

## 📂 Repository Structure

```text
BridgeMIL_release/
├── config/                         # Backbone and training configurations
│   ├── EEGNet.yaml
│   ├── Conformer.yaml
│   ├── LCADNet.yaml
│   ├── DSAINet.yaml
│   └── MTDNet.yaml
├── figures/
│   ├── Figure 1.png                # Why inherited labels and end-to-end MIL are limited
│   └── Figure 2.png                # Two-stage BridgeMIL framework
├── models/                         # Backbone implementations
├── train/
│   ├── majority_vote.py            # Instance classifier + subject majority vote
│   ├── end_to_end_mil.py           # Additive, Attention, MILLET, and TimeMIL
│   ├── supcon.py                   # SupCon Stage 1 + shared Attention-MIL Stage 2
│   ├── masked_reconstruction.py    # Masked reconstruction + shared Stage 2
│   └── bridgemil.py                # Proposed BridgeMIL pipeline
├── utils/                          # Prepared-data loading, subject splits, MIL pooling, and utilities
├── DATASET.md                      # Preparation protocol and prepared LMDB contract
└── requirements.txt
```

## 🛠️ Installation

Python **3.10 or later** is recommended.

From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

A CUDA-capable GPU is strongly recommended for full cross-validation experiments, although the scripts fall back to CPU when CUDA is unavailable.

## 🧠 Prepared data

This release contains the training code and an LMDB reader, but does not distribute
the scripts that process the original clinical EEG files. See [DATASET.md](DATASET.md)
for the preparation protocol, channel order, subject order, and exact LMDB input format.
The raw datasets must be obtained under their own access and license conditions.

Place a compatible LMDB directory at `data/<dataset>/`, or pass its location
with `--lmdb-path`. The supported dataset names are `ADFTD`,
`Mumtaz2017`, and `Rockhill2021`. The subject order and labels must match
the study protocol: `utils/util.py` uses dataset-specific subject indices to
construct cross-validation folds. A prepared LMDB with missing or reordered
subjects cannot reproduce the published folds.

The LMDB contains segmented, unnormalized windows. For each fold, channel-wise
z-score statistics are computed from training subjects and applied to the
validation and test subjects. Fold assignments are not stored in the LMDB.

After preparing a compatible LMDB, check that the reader can load it:

```bash
python -c "from utils.load_data import load_data; x, y, classes, channels, times = load_data('ADFTD'); print(len(x), classes, channels, times)"
```

This example expects the LMDB at `./data/ADFTD`. To use another location, pass
`lmdb_path='/path/to/your/ADFTD'` to `load_data`. Loading successfully checks
the basic interface; it does not verify subject ordering, labels, or whether
preprocessing matches the study protocol. Check those against [DATASET.md](DATASET.md)
before interpreting cross-validation results.

## 🚀 Quick Start

The following command runs BridgeMIL with EEGNet on ADFTD for one complete subject-level cross-validation seed:

```bash
python train/bridgemil.py \
  --config config/EEGNet.yaml \
  --dataset ADFTD \
  --seed 0 \
  --device 0 \
  --lmdb-root ./data
```

Default evaluation uses:

- **10 folds** for ADFTD and Mumtaz2017
- **5 folds** for Rockhill2021
- one fold for testing, one fold for validation, and the remaining folds for training

Use `--fold K` to override the default fold number for a diagnostic run. A single command evaluates every test fold for one seed and reports fold-level accuracy/F1 followed by the overall mean and standard deviation across folds.

## 🔬 Available Methods

| Method in the paper | Entry point | Additional argument |
|---|---|---|
| Majority Vote | `train/majority_vote.py` | — |
| Additive MIL | `train/end_to_end_mil.py` | `--mil additive` |
| Attention MIL | `train/end_to_end_mil.py` | `--mil attention` |
| MILLET | `train/end_to_end_mil.py` | `--mil millet` |
| TimeMIL | `train/end_to_end_mil.py` | `--mil timemil` |
| SupCon + Attention MIL | `train/supcon.py` | — |
| Masked Reconstruction + Attention MIL | `train/masked_reconstruction.py` | — |
| **BridgeMIL** | `train/bridgemil.py` | — |

Example: end-to-end Attention MIL

```bash
python train/end_to_end_mil.py \
  --config config/EEGNet.yaml \
  --dataset ADFTD \
  --mil attention \
  --seed 0 \
  --device 0 \
  --lmdb-root ./data
```

Example: SupCon followed by the same Stage-2 protocol used by BridgeMIL

```bash
python train/supcon.py \
  --config config/EEGNet.yaml \
  --dataset ADFTD \
  --seed 0 \
  --device 0 \
  --lmdb-root ./data
```

Both alternative two-stage baselines use attention-based MIL and the same instance-level feature-retention mechanism in Stage 2, so the comparison isolates the Stage-1 objective.

## ⚙️ Useful Arguments

Common arguments:

- `--config`: backbone YAML file
- `--dataset`: `ADFTD`, `Mumtaz2017`, or `Rockhill2021`
- `--seed`: random seed; when omitted, the seed in the YAML file is used
- `--device`: CUDA device index
- `--lmdb-root`: parent directory containing `<dataset>/`
- `--lmdb-path`: exact LMDB path, overriding `--lmdb-root`
- `--fold`: optional fold-count override

Key BridgeMIL arguments:

- `--ssl-epochs` / `--ssl-batch-size`: Stage-1 schedule
- `--ssl-nearby-max-offset`: maximum temporal distance for nearby-window pairs
- `--ssl-subbag-size`: number of windows sampled per random sub-bag
- `--ssl-sim-coef`, `--ssl-var-coef`, `--ssl-cov-coef`: Stage-1 loss weights
- `--mil-epochs` / `--mil-batch-size`: Stage-2 schedule
- `--enc-lr` / `--mil-lr`: encoder and MIL-head learning rates
- `--stage2-freeze-encoder-epochs`: initial Stage-2 encoder-freezing period
- `--retain-lambda`: instance feature-retention coefficient; set to `0` for the no-retention ablation
- `--retain-max-instances`: maximum valid instances sampled for each retention-loss computation

The command-line defaults in `train/bridgemil.py` match the main implementation settings described in the paper.


## 📚 Citation

Citation information will be added when the paper becomes publicly available. Until then, please refer to the work by its title:

> **Rethinking EEG-Based Disease Diagnosis: Decoupling Instance Representation Learning from Subject-Level Supervision**

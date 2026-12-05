# SkillNexa Model Fine-Tuning Assignment

**Assignment:** AI & Automation – Model Fine-Tuning  
**Client:** Priya Sen  
**Job ID:** `xFQqVgXUF0CKclknBOTJ`  
**Assignment Reference:** `ZlwrDATNoQTSi7F4vAMofyLXlK92_xFQqVgXUF0CKclknBOTJ`  
**Contributor:** Vaibhav Chaudhary

---

## Objective

Fine-tune three binary intent classifiers using a supplied local training script, a fixed dataset, and a specified configuration. Achieve at least 90% validation accuracy on each model and deliver all execution evidence.

---

## Models

| Model ID | Task | Label 0 | Label 1 |
|----------|------|---------|---------|
| PS-01 | Binary intent classification | `delivery` | `billing` |
| PS-02 | Binary intent classification | `access` | `technical` |
| PS-03 | Binary intent classification | `refund` | `product` |

---

## Dataset

| Property | Value |
|----------|-------|
| Source file | `INPUT_FILES/Clean_Data_Matrix.csv` |
| Total records | 240 |
| Training records per model | 60 |
| Validation records per model | 20 |
| Models | 3 |

Records are split at the data level: each row in `Clean_Data_Matrix.csv` carries a `model_id` and a `split` column (`train` or `validation`). There is no overlap between training and validation rows for any model.

---

## Training Configuration

All three models share the same hyperparameters, as specified in `Model_Configuration.json`:

| Parameter | Value |
|-----------|-------|
| Epochs | 12 |
| Learning rate | 0.15 |
| Seed | 42 |

---

## Validation Results

| Model | Validation Records | Correct | Accuracy | Status |
|-------|--------------------|---------|----------|--------|
| PS-01 | 20 | 20 | 100% | ✅ PASS |
| PS-02 | 20 | 20 | 100% | ✅ PASS |
| PS-03 | 20 | 20 | 100% | ✅ PASS |

All models exceeded the required 90% accuracy threshold. Results are taken directly from the execution logs in `runs/`.

---

## How to Run the Training Script

The training script is located at `INPUT_FILES/train.py`. Run it from the `INPUT_FILES/` directory:

```bash
cd INPUT_FILES
python train.py --config ../Model_Configuration.json --out ../runs
```

**Arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--config` | `Model_Configuration_Starter.json` | Path to the JSON configuration file |
| `--out` | `runs` | Directory where output artifacts are written |

The script trains all models defined in `base_models.json` in a single run and writes one execution log, one predictions CSV, and one weights checkpoint per model to the output directory.

---

## Requirements

**Python version:** 3.x (standard library only — no third-party packages required)

**Standard library modules used:**

- `argparse`
- `csv`
- `json`
- `math`
- `random`
- `hashlib`
- `pathlib`
- `datetime`

No `pip install` step is needed.

---

## Implementation Notes

The classifier is a **fixed-vocabulary sigmoid-based linear bag-of-words classifier** with **online error-driven weight updates**. Specifically:

- Each model starts from a pre-initialised weight dictionary (`base_models.json`) covering a fixed vocabulary. Words outside the vocabulary are ignored at inference time.
- The prediction function computes a dot product of token weights plus a bias term, clips the result to `[-60, 60]` to prevent overflow, and passes it through a sigmoid to produce a probability in `(0, 1)`.
- During training, for each example the algorithm computes a scalar error (`target − prediction`), scales it by the learning rate, and adds the delta to every in-vocabulary token weight and to the bias. This is a form of online perceptron-style update, **not** batch gradient descent or a standard logistic-regression optimizer.
- The vocabulary is closed: no new tokens are added during training. Only tokens already present in `model['weights']` are updated.
- The training set is shuffled once per epoch using `random.Random(seed)`, ensuring reproducibility.
- The script is **not** a transformer, large language model, or neural network of any kind.

---

## Repository Structure

```
.
├── INPUT_FILES/
│   ├── Assigned_Model_Register.csv      # Model IDs, tasks, and label definitions
│   ├── base_models.json                 # Pre-initialised weight dictionaries for all models
│   ├── Clean_Data_Matrix.csv            # Full 240-record dataset (train + validation)
│   ├── Fine_Tuning_Checklist.csv        # Input copy of the 24-item checklist
│   ├── Fine_Tuning_Handbook.txt         # Assignment process handbook
│   ├── Model_Configuration_Starter.json # Starter configuration (default for train.py)
│   ├── Technical_Specification_Sheet.txt# Technical requirements specification
│   └── train.py                         # Original unmodified training script
├── runs/
│   ├── PS-01_execution.json             # Execution log: timestamps, config, accuracy, SHA-256
│   ├── PS-01_predictions.csv            # Per-record expected vs predicted labels
│   ├── PS-01_weights.json               # Final trained weight checkpoint
│   ├── PS-02_execution.json
│   ├── PS-02_predictions.csv
│   ├── PS-02_weights.json
│   ├── PS-03_execution.json
│   ├── PS-03_predictions.csv
│   └── PS-03_weights.json
├── base_models_original_backup.json     # Pre-training snapshot of base_models.json
├── COMPLETION_NOTE.txt                  # Summary of completed work and pending actions
├── Detailed_Model_Fine_Tuning_Report.pdf# Full technical report
├── Final_Operational_Summary.pdf        # Executive summary report
├── Fine_Tuning_Checklist.csv            # Completed 24-item submission checklist
├── Model_Configuration.json             # Approved training configuration used for submission
├── README.md                            # This file
└── .gitignore
```

---

## Run Artifacts (`runs/`)

Each model produces three files:

**`<model_id>_execution.json`** — The primary evidence record. Contains:
- `model_id`, `started_utc`, `finished_utc`
- Full training configuration (`epochs`, `learning_rate`, `seed`)
- `source_sha256`: SHA-256 hash of `Clean_Data_Matrix.csv` at training time
- `training_count`, `validation_count`
- `baseline_accuracy`: accuracy before any training (random-weight baseline)
- `accuracy`: final validation accuracy after all epochs
- `status`: `PASS` if accuracy ≥ 0.90, otherwise `REVIEW`

**`<model_id>_predictions.csv`** — Row-by-row validation results with columns:
`record_id`, `expected_label`, `predicted_label`

**`<model_id>_weights.json`** — The trained model: the full weight dictionary and bias value after the final epoch.

---

## PDF Reports

**`Final_Operational_Summary.pdf`** — Executive-level summary covering assignment context, model results, accuracy table, and submission status. Intended for the client reviewer.

**`Detailed_Model_Fine_Tuning_Report.pdf`** — Full technical report covering the training methodology, per-model evidence, checklist completion, and implementation details.

---

## Data Split and Validation Methodology

The dataset split is **pre-defined in the source CSV**, not computed at runtime. Each record has a `split` field set to either `train` or `validation`. The script filters by `model_id` and `split` to produce separate training and validation sets. Validation records are never seen during training. The baseline accuracy (before training) is recorded in the execution log for reference.

---

## License

This repository contains assignment deliverables submitted to SkillNexa. All files are provided for evaluation purposes only.

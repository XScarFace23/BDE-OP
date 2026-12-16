# BDE-OP

BDE-OP combines Qwen2.5-3B Base, a process ontology, and graph alignment for process trace anomaly detection and explanation. It builds model-local semantic evidence from BPMN metadata and structural evidence from execution alignment. Training and evaluation use the joint evidence configuration in [configs/bde_op/joint.json](configs/bde_op/joint.json).

- [bde_op/](bde_op/) organizes semantic and structural evidence, validates artifacts, and builds model input.
- [process_evidence/](process_evidence/) compiles workflow graphs, aligns traces, and extracts source metadata.
- [fine-tune-qwen.py](fine-tune-qwen.py) and [eval-qwen.py](eval-qwen.py) train and evaluate Qwen adapters.

## Setup

Use Python 3.11. Run commands from the repository root. For QLoRA training and model evaluation, install a CUDA-enabled PyTorch build appropriate for your GPU before installing the requirements.

```sh
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests
python -B run-bde-op.py --plan
```

Tokenizer integration tests run when a tokenizer is available. Use the default local model directory or set the BDE_OP_BASE_TOKENIZER environment variable to a local model directory.

## Inputs and execution

This repository distributes implementation code and configuration. Supply the protocol splits and source process models under their own terms. Download Qwen2.5-3B Base separately with the included downloader, which verifies the pinned public model revision.

```sh
python -B -m experiments.qwen_base.download
```

Place the six JSONL splits in `dataset/protocol_100k/` as `train_D1.jsonl`, `test_D1.jsonl`, `test_D1_cause.jsonl`, and their D2 counterparts. Records bind each trace to its process revision via `source_dataset`, `original_model_id`, `model_id`, and `group_id`. The group ID is the hash of the source BPMN payload, computed with `process_evidence.config.fingerprint`. Supply `trace` as a comma-separated activity sequence and supervision as `label` (`normal` or `anomalous`) and `cause` (empty for normal traces). The experiment runner expects 100,000 training records, 10,000 detection records, and 5,000 cause records per protocol.

Point the catalog builder at the authorized source files. BPMAI uses model JSON named by model ID, FBPM uses BPMN XML identified by its relative path, and SAP-SAM uses CSV shards containing `model_id`, `namespace`, and `model_json`. For source types absent from the protocol, supply empty directories.

```sh
python -B build-bde-op-catalog.py index --bpmai dataset/BPMAI/models --fbpm dataset/FBPM --sap dataset/sap_sam/models
python -B build-bde-op-catalog.py compile
python -B build-bde-op-catalog.py report
python -B -u run-bde-op.py --model-path Qwen2.5-3B --seed 43
```

The runner first prepares and validates the joint evidence, then trains separate D1 and D2 LoRA adapters and evaluates detection and cause generation. It writes generated files under `runs/seed-43/`. Add `--resume-training` to resume a complete checkpoint while keeping the same inputs, seed, and output directory.

The published method identifier is `bde_op_v1`. The repository fingerprints its code and configuration. Build the catalog and prepare evidence with this checkout before training.

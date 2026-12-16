# BDE-OP

BDE-OP detects anomalies in business process execution traces and generates explanations. It combines **Qwen2.5-3B Base**, a **process ontology**, and **graph alignment**. The ontology extracts activity context from BPMN metadata. Graph alignment compares the observed trace with the process model to identify structural deviations. The joint configuration supplies the complete trace and selected evidence to Qwen.

## Quick start

Use Python 3.11 and run the commands from the repository root. Install a CUDA-enabled PyTorch build for your GPU before installing the project dependencies. Training and model evaluation require CUDA.

```sh
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests
python -B run-bde-op.py --plan
```

The plan command prints the configuration without loading model weights. Tokenizer integration tests use a local `Qwen2.5-3B/` directory or the path set in `BDE_OP_BASE_TOKENIZER`.

## Prepare the inputs

The repository contains code and configuration. Obtain the model weights, protocol splits, and source process models separately. The downloader verifies the pinned public revision of Qwen2.5-3B Base.

```sh
python -B -m experiments.qwen_base.download
```

Place the following JSONL files in `dataset/protocol_100k/`.

| Split | D1 | D2 | Records per protocol |
| --- | --- | --- | ---: |
| Training | `train_D1.jsonl` | `train_D2.jsonl` | 100,000 |
| Detection | `test_D1.jsonl` | `test_D2.jsonl` | 10,000 |
| Cause explanation | `test_D1_cause.jsonl` | `test_D2_cause.jsonl` | 5,000 |

Each record uses `source_dataset`, `original_model_id`, `model_id`, and `group_id` to identify its source process and revision. Compute `group_id` from the source payload with `process_evidence.config.fingerprint`. Provide `trace` as a comma-separated activity sequence and `label` as `normal` or `anomalous`. The `cause` field contains the reference explanation and is empty for normal traces.

| Source | Input format |
| --- | --- |
| BPMAI | Model JSON files named by model ID |
| FBPM | BPMN XML files identified by their paths relative to the FBPM directory |
| SAP-SAM | CSV shards containing `model_id`, `namespace`, and `model_json` |

Set the catalog builder's input paths to your source directories. Supply empty directories for source types absent from the protocol.

```sh
python -B build-bde-op-catalog.py index --bpmai dataset/BPMAI/models --fbpm dataset/FBPM --sap dataset/sap_sam/models
python -B build-bde-op-catalog.py compile
python -B build-bde-op-catalog.py report
```

## Run and inspect an experiment

```sh
python -B -u run-bde-op.py --model-path Qwen2.5-3B --seed 43
```

The runner prepares and validates the joint evidence, then trains separate D1 and D2 LoRA adapters and evaluates detection and cause explanation. The joint configuration is in [configs/bde_op/joint.json](configs/bde_op/joint.json). Build the catalog and evidence in this checkout so their fingerprints match the implementation identified by `bde_op_v1`.

| Output | Default location for seed 43 |
| --- | --- |
| Run configuration and state | `runs/seed-43/run_recipe.json` and `runs/seed-43/run_state.json` |
| Logs, checkpoints, and adapters | `runs/seed-43/logs/`, `runs/seed-43/checkpoints/`, and `runs/seed-43/adapters/` |
| Detection and explanation metrics | `runs/seed-43/results/summary.txt`, `detection-summary.csv`, and `cause-summary.csv` in the same results directory |

Detection reports precision, recall, F1, and accuracy. Cause explanation reports ROUGE-2 and ROUGE-L. To resume a complete training checkpoint, add `--resume-training` to the original command and keep the same seed, inputs, and output directory.

## Repository map

| Path | Role |
| --- | --- |
| [bde_op/](bde_op/) | Organizes semantic and structural evidence and builds Qwen input |
| [process_evidence/](process_evidence/) | Compiles workflow graphs, aligns traces, and extracts source metadata |
| [prepare-bde-op.py](prepare-bde-op.py) | Prepares and validates evidence for individual splits |
| [fine-tune-qwen.py](fine-tune-qwen.py) and [eval-qwen.py](eval-qwen.py) | Train and evaluate Qwen adapters |
| [tests/](tests/) | Covers evidence generation, input formatting, and experiment orchestration |

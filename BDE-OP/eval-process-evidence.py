"""BDE-OP structure-only baseline; no Qwen, labels used only for scoring.

Consumes graph_only evidence. Unknown cases stay in the denominator as abstentions.
Reports conformance to the CLEANED model, not guaranteed real business validity.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from process_evidence.config import EvidenceConfig, fingerprint
from process_evidence.ontology import Ontology
from process_evidence.pipeline import get_evidence, validate_evidence
from process_evidence.sources import read_jsonl
from qwen_evidence import artifact_recipe


def score(rows):
    counts = Counter()
    predictions = []
    for row in rows:
        evidence = get_evidence(row)
        result = evidence.get("alignment") or {}
        best = result.get("optimum")
        predicted = "" if best is None else "normal" if best[0] == 0 else "anomalous"
        label = row["label"]
        if label not in {"normal", "anomalous"}:
            raise ValueError("Invalid ground-truth label")
        counts["samples"] += 1
        counts["covered"] += bool(predicted)
        counts["correct"] += predicted == label
        if predicted == "anomalous":
            counts["tp" if label == "anomalous" else "fp"] += 1
        if label == "anomalous" and predicted != "anomalous":
            counts["fn_including_abstentions"] += 1
        counts["availability:" + evidence["availability"]] += 1
        predictions.append(dict(index=len(predictions), predicted_label=predicted, reference_label=label,
                                model_id=row.get("model_id"), input_hash=evidence["input_hash"]))
    n = counts["samples"]
    if not n:
        raise ValueError("Empty evaluation dataset")
    precision = counts["tp"] / max(1, counts["tp"] + counts["fp"])
    recall = counts["tp"] / max(1, counts["tp"] + counts["fn_including_abstentions"])
    return predictions, dict(counts=dict(counts), coverage=counts["covered"]/n,
        scores=dict(precision=precision, recall=recall,
                    f1=2*precision*recall/(precision+recall) if precision+recall else 0.0,
                    accuracy=counts["correct"]/n),
        unknown_policy="abstain, retained in all-sample accuracy/recall denominators")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--config", default="configs/evidence/graph_only.json")
    parser.add_argument("--output_path", required=True)
    args = parser.parse_args()
    config = EvidenceConfig.load(args.config)
    if config.ontology or not config.graph or not config.multiple_mappings:
        raise ValueError("Structural baseline requires graph on, ontology off and all exact mappings")
    ontology = Ontology()
    artifact_recipe(args.data_path, config, ontology)
    path = Path(args.output_path)
    if path.exists() or Path(str(path) + ".metrics.json").exists():
        raise FileExistsError(path)

    def checked_rows():
        for row in read_jsonl(args.data_path):
            validate_evidence(row, get_evidence(row), config, ontology)
            yield row

    predictions, metrics = score(checked_rows())
    metrics.update(config_hash=config.key, data_path=str(Path(args.data_path).resolve()))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in predictions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    Path(str(path) + ".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

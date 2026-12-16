"""Compare a fixed BDE-OP evidence policy against Qwen without changing its input evidence."""
import argparse
import json
from pathlib import Path

from bde_op.comparator import score
from bde_op.pipeline import validate_evidence
from bde_op.runtime import load_backend, load_ontology
from process_evidence.pipeline import get_evidence
from process_evidence.sources import read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--config", default="configs/bde_op/joint.json")
    parser.add_argument("--ontology", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--include_rules", action="store_true")
    args = parser.parse_args()
    config, backend = load_backend(args.config)
    if getattr(config, "method", None) != "bde_op_v1":
        parser.error("Use BDE-OP v1 config and evidence")
    ontology = load_ontology(config, args.ontology)
    recipe = backend.artifact_recipe(args.data_path, config, ontology)
    output = Path(args.output_path)
    if output.exists() or Path(str(output)+".metrics.json").exists():
        raise FileExistsError(output)
    def rows():
        for row in read_jsonl(args.data_path):
            validate_evidence(row, get_evidence(row), config, ontology)
            yield row
    predictions, metrics = score(rows(), args.include_rules)
    metrics.update(config_hash=config.key, input_recipe=recipe,
                   explanation_metrics="Template explanations saved; this command reports detection metrics only")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        for row in predictions:
            stream.write(json.dumps(row, ensure_ascii=False)+"\n")
    Path(str(output)+".metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "input_recipe"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

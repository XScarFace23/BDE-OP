"""Prepare/validate new BDE-OP evidence or export a local ontology; never regenerate the fixed dataset."""
import argparse
import json
from pathlib import Path

from bde_op.artifacts import boundary, prepare_file, protect_output, validate_file, write_json
from bde_op.knowledge import model_scope
from bde_op.runtime import load_backend, load_ontology
from bde_op.semantics import LocalOntology
from process_evidence.execution import ExecutionNet
from process_evidence.sources import Catalog, read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["augment", "validate", "export-ontology", "review"])
    parser.add_argument("--protocol_dir", default="dataset/protocol_100k")
    parser.add_argument("--catalog", default="artifacts/process_evidence/catalog.sqlite")
    parser.add_argument("--config", default="configs/bde_op/joint.json")
    parser.add_argument("--ontology", required=True, help="Explicit knowledge_D1.json or knowledge_D2.json")
    parser.add_argument("--input", help="One immutable protocol JSONL")
    parser.add_argument("--output", required=True, help="New output outside the immutable protocol")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--source_dataset")
    parser.add_argument("--original_model_id")
    args = parser.parse_args()
    config, _ = load_backend(args.config)
    if getattr(config, "method", None) != "bde_op_v1":
        parser.error("Use a configuration from configs/bde_op/")
    ontology = load_ontology(config, args.ontology)
    protect_output(args.output, args.protocol_dir)
    if args.stage in {"augment", "validate"}:
        if not args.input:
            parser.error("augment/validate require --input")
        if args.stage == "augment":
            report = prepare_file(args.input, args.output, config, ontology, args.catalog, args.protocol_dir, args.resume)
        else:
            report = validate_file(args.input, args.output, config, ontology)
    else:
        output = Path(args.output)
        if output.exists():
            raise FileExistsError(output)
        training = boundary(ontology, args.protocol_dir)
        catalog = Catalog(args.catalog, readonly=True)
        try:
            if args.stage == "export-ontology":
                if not args.source_dataset or not args.original_model_id:
                    parser.error("export-ontology requires --source_dataset and --original_model_id")
                model = catalog.get(args.source_dataset, args.original_model_id)
                if not model or model["compile_status"] != "ok":
                    raise ValueError("Choose a compiled source BPMN")
                record = dict(source_dataset=args.source_dataset, original_model_id=args.original_model_id, group_id=model["raw_hash"])
                context = LocalOntology(model, record)
                net = ExecutionNet(json.loads(model["tree"]))
                report = context.document(net.activities, json.loads(model["provenance"])["raw_node_candidates"])
            else:
                # Source text is review material, never automatic alias/rule assertions.
                models, candidates = set(), []
                for row in read_jsonl(training["train_source"]):
                    scope = model_scope(row)
                    key = tuple(scope.values())
                    if key in models:
                        continue
                    models.add(key)
                    model = catalog.get(row["source_dataset"], str(row["original_model_id"]))
                    if not model or model["compile_status"] != "ok":
                        continue
                    context = LocalOntology(model, row)
                    for raw_id, facts in context.context.facts.items():
                        if any(v["relation"] in {"has_documentation", "has_annotation", "glossary_reference"} for v in facts):
                            candidates.append(dict(model_scope=scope, raw_node_id=raw_id,
                                activity_label=context.context.nodes[raw_id]["label"], facts=facts,
                                review_status="unreviewed", proposed_aliases=[], proposed_rules=[]))
                report = dict(purpose="Training-side source material for human review; NOT a loadable ontology",
                              protocol=ontology.protocol, training_boundary=training, candidates=candidates)
            output.parent.mkdir(parents=True, exist_ok=True)
            write_json(output, report)
        finally:
            catalog.close()
    print(json.dumps({k: v for k, v in report.items() if k not in {"candidates", "entities", "facts", "execution_bindings", "schema"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

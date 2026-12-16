"""Evaluate a Qwen BDE-OP adapter on D1/D2 detection or cause datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import torch
import datasets
from peft import PeftModel
from rouge import Rouge
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tqdm import tqdm

from qwen_common import extract_label, format_for_generation, input_device, load_4bit_model, load_tokenizer, runtime_info
from process_evidence.sources import file_hash


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="Qwen2.5-3B")
    parser.add_argument("--adapter_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--evidence_config", default=None)
    parser.add_argument("--ontology", default="configs/evidence/ontology.json")
    parser.add_argument("--max_length", type=int, default=1024,
                        help="Enhanced prompt + generation budget; complete traces are never truncated.")
    parser.add_argument("--task", choices=["detection", "cause"], default=None)
    parser.add_argument("--output_path", default=None,
                        help="Write raw predictions and a metrics JSON without overwriting existing results.")
    parser.add_argument("--check_explanations", action="store_true",
                        help="Record optional reference/conflict diagnostics; never rewrite generations.")
    return parser.parse_args()


def extract_cause(text: str) -> str:
    """Remove the classification sentence so ROUGE measures the explanation."""
    text = text.strip()
    text = re.sub(
        r"^the\s+trace\s+is\s+(?:normal|anomalous)\s*[.!]?\s*",
        "",
        text,
        count=1,
        flags=re.IGNORECASE,
    )
    return text.strip()


def main():
    args = parse_args()
    evidence_config = ontology = None
    from bde_op.runtime import load_backend, load_ontology
    evidence_config, evidence_backend = load_backend(args.evidence_config)
    if args.evidence_config:
        ontology = load_ontology(evidence_config, args.ontology)
        if evidence_config.ontology or evidence_config.graph:
            evidence_backend.artifact_recipe(args.data_path, evidence_config, ontology)
    recipe = evidence_backend.check_adapter_recipe(args.adapter_path, evidence_config, ontology)
    if args.batch_size < 1 or args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("Batch size, generation budget and limit must be positive")
    prediction_path = Path(args.output_path) if args.output_path else None
    if (args.check_explanations or (evidence_config and evidence_config.check_explanations)) and prediction_path is None:
        raise ValueError("Explanation diagnostics need --output_path so their results can be inspected")
    if prediction_path:
        if prediction_path.exists() or Path(str(prediction_path) + ".metrics.json").exists():
            raise FileExistsError("Use a new output_path to preserve previous results")
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(args.model_path, padding_side="left")
    model, compute_dtype = load_4bit_model(args.model_path)
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    ds = datasets.load_dataset("json", data_files=args.data_path, split="train")
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    is_cause = args.task == "cause" if args.task else "cause" in args.data_path.lower()
    all_pred, all_gt, cause_pred, cause_gt = [], [], [], []
    device = input_device(model)
    output_rows = []
    evidence_budget_omissions = 0
    run_info = dict(model_path=args.model_path, adapter_path=args.adapter_path,
                    data_path=args.data_path, max_length=args.max_length,
                    max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                    limit=args.limit, deterministic_generation=True,
                    evidence_config=evidence_config.as_dict() if evidence_config else None,
                    data_sha256=file_hash(args.data_path),
                    adapter_training_recipe=recipe,
                    runtime=runtime_info(compute_dtype))

    for start in tqdm(range(0, len(ds), args.batch_size), desc="Evaluating"):
        batch = ds[start : start + args.batch_size]
        traces = batch["trace"]
        if evidence_config is None or not (evidence_config.ontology or evidence_config.graph):
            prompts = [format_for_generation(tokenizer, t, ask_cause=is_cause) for t in traces]
        else:
            records = [dict(zip(batch, values)) for values in zip(*(batch[key] for key in batch))]
            prepared = [evidence_backend.format_evidence_generation(row, tokenizer, args.max_length, args.max_new_tokens,
                        evidence_config, ontology, ask_cause=is_cause) for row in records]
            prompts = [value[0] for value in prepared]
            evidence_budget_omissions += sum(value[1]["omitted_for_budget"] for value in prepared)
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        new_tokens = generated[:, inputs["input_ids"].shape[1] :]
        outputs = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        if prediction_path:
            for offset, text in enumerate(outputs):
                row = {key: batch[key][offset] for key in batch}
                output_row = dict(index=start+offset, model_id=row.get("model_id"), trace=row["trace"],
                                  reference_label=row.get("label"), reference_cause=row.get("cause"),
                                  prediction=text, predicted_label=extract_label(text))
                if args.check_explanations or (evidence_config and evidence_config.check_explanations):
                    output_row["consistency_diagnostics"] = evidence_backend.check_output_references(text, extract_label(text), row)
                output_rows.append(output_row)
        if is_cause:
            cause_pred.extend([extract_cause(x) for x in outputs])
            cause_gt.extend(batch["cause"])
        else:
            all_pred.extend([extract_label(x) for x in outputs])
            all_gt.extend(batch["label"])

    if is_cause:
        # Missing explanations receive zero, not an exception or a dropped sample.
        totals = {name: {metric: 0.0 for metric in ('p','r','f')} for name in ('rouge-2','rouge-l')}
        if not cause_gt:
            raise ValueError('Empty evaluation dataset')
        for prediction, reference in zip(cause_pred, cause_gt):
            if prediction.strip() and reference.strip():
                values = Rouge().get_scores(prediction, reference)[0]
                for name in totals:
                    for metric in totals[name]:
                        totals[name][metric] += values[name][metric]
        scores = {name: {metric: value / len(cause_gt) for metric,value in metrics.items()}
                  for name,metrics in totals.items()}
        if prediction_path:
            _write_results(prediction_path, output_rows, dict(task="cause", samples=len(cause_gt),
                           scores=scores, evidence_budget_omissions=evidence_budget_omissions,
                           config_hash=recipe["config_hash"] if recipe else None, run=run_info))
        print(f"samples: {len(cause_gt)}")
        print("ROUGE-2: precision={p:.6f}, recall={r:.6f}, f1={f:.6f}".format(**scores["rouge-2"]))
        print("ROUGE-L: precision={p:.6f}, recall={r:.6f}, f1={f:.6f}".format(**scores["rouge-l"]))
        return

    if not all_gt:
        raise ValueError("Empty evaluation dataset")
    detection_scores = dict(precision=float(precision_score(all_gt, all_pred, labels=['anomalous'], average=None, zero_division=0)[0]),
                            recall=float(recall_score(all_gt, all_pred, labels=['anomalous'], average=None, zero_division=0)[0]),
                            f1=float(f1_score(all_gt, all_pred, labels=['anomalous'], average=None, zero_division=0)[0]),
                            accuracy=float(accuracy_score(all_gt, all_pred)))
    if prediction_path:
        _write_results(prediction_path, output_rows, dict(task="detection", samples=len(all_gt), scores=detection_scores,
                       invalid_predictions=all_pred.count(''), evidence_budget_omissions=evidence_budget_omissions,
                       config_hash=recipe["config_hash"] if recipe else None, run=run_info))
    print(f"invalid predictions: {all_pred.count('')}")
    labels = ["normal", "anomalous"]
    print(f"samples: {len(all_gt)}")
    print(f"predicted labels: {dict((x, all_pred.count(x)) for x in labels)}")
    print(f"ground-truth labels: {dict((x, all_gt.count(x)) for x in labels)}")
    print(f"precision: {precision_score(all_gt, all_pred, labels=['anomalous'], average=None, zero_division=0)[0]:.6f}")
    print(f"recall: {recall_score(all_gt, all_pred, labels=['anomalous'], average=None, zero_division=0)[0]:.6f}")
    print(f"f1: {f1_score(all_gt, all_pred, labels=['anomalous'], average=None, zero_division=0)[0]:.6f}")
    print(f"accuracy: {accuracy_score(all_gt, all_pred):.6f}")


def _write_results(path, rows, metrics):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    Path(str(path) + ".metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Full-trace prompts, typed evidence and adapter recipes for BDE-OP only."""
from copy import deepcopy
import json
from pathlib import Path
import re

from bde_op_quality import tokenize_checked
from process_evidence.config import fingerprint
from process_evidence.pipeline import get_evidence
from process_evidence.sources import file_hash
from qwen_evidence import (PROMPT_EVIDENCE_KINDS, base_messages, check_output_references,
                           ids, prompt_evidence_items)
from qwen_prompts import SYSTEM_PROMPT

from . import VERSION
from .config import engine_signature
from .pipeline import validate_evidence

EVIDENCE_SYSTEM = (
    SYSTEM_PROMPT + " Use the complete trace with the supplied model-local semantic and execution evidence. "
    "Semantic metadata describes source-model context; object associations and prose alone do not prove order, causality or permissions. "
    "Reviewed prerequisites apply only in their stated process and trace scope. "
    "Structural replay concerns the supplied cleaned process, not every business requirement. "
    "Keep alternative mappings, loop rounds, branch scopes and reliability separate. "
    "Unknown evidence is inconclusive; a deviation hypothesis is not a unique business cause. "
    "Base explanations on actual trace/model activities and evidence; do not invent missing attributes or cite evidence IDs."
)


def prompt_signature():
    root = Path(__file__).resolve().parents[1]
    return fingerprint(dict(system=EVIDENCE_SYSTEM, engine=engine_signature(),
        code={name: file_hash(root/name) for name in ("qwen_evidence.py", "qwen_prompts.py", "bde_op_quality.py", "bde_op_cause.py")}))


def budgeted_messages(record, tokenizer, config, ontology, max_length,
                      training=False, ask_cause=False, reserve_tokens=0):
    base = base_messages(record, training, ask_cause)
    def count(value):
        return len(ids(tokenizer.apply_chat_template(value, tokenize=True, add_generation_prompt=not training)))
    length = count(base)
    budget = max_length - reserve_tokens
    if length > budget:
        raise ValueError("over_max_length_without_evidence: the complete trace/answer must be preserved")
    meta = dict(shown_items=0, omitted_for_budget=False, input_tokens=length, evidence_tokens=0, availability="disabled",
                **{f"shown_{kind}_items": 0 for kind in PROMPT_EVIDENCE_KINDS})
    if not config.ontology and not config.graph:
        return base, meta
    evidence = get_evidence(record)
    validate_evidence(record, evidence, config, ontology)
    meta["availability"] = evidence["availability"]
    items = prompt_evidence_items(evidence, config)
    # Full identity/provenance remains in the audited JSONL. The prompt uses a
    # single local scope reference instead of repeating content hashes per item.
    for item in items:
        item["scope"] = {k: v for k, v in item["scope"].items()
                         if k not in {"source_dataset", "original_model_id", "raw_hash", "model_scope"}}
        item["scope"]["process"] = "supplied_model"
        if item["kind"] == "model_semantics":
            item["provenance"] = dict(basis="explicit_metadata", process="supplied_model")
    initial_count = len(items)
    while True:
        messages = deepcopy(base)
        messages[0]["content"] = EVIDENCE_SYSTEM
        payload = dict(model_scope=evidence["model_scope"], availability=evidence["availability"], items=items)
        if config.uncertainty and evidence.get("alignment"):
            payload["search"] = {k: evidence["alignment"][k] for k in ("optimum_proven", "alternatives_complete", "limit_reason")}
        messages[1]["content"] += "\n<process_evidence>" + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "</process_evidence>"
        total = count(messages)
        if total <= budget and total-length <= config.max_evidence_tokens:
            meta.update(shown_items=len(items), input_tokens=total, evidence_tokens=total-length,
                        omitted_for_budget=len(items) < len(evidence["items"]),
                        **{f"shown_{kind}_items": sum(v["kind"] == kind for v in items) for kind in PROMPT_EVIDENCE_KINDS})
            return messages, meta
        if items:
            items.pop()
        else:
            meta["omitted_for_budget"] = initial_count > 0 or bool(evidence["items"])
            return base, meta


def tokenize_evidence(record, tokenizer, max_length, config, ontology):
    baseline = tokenize_checked(record, tokenizer, max_length)
    if not config.ontology and not config.graph:
        return dict(baseline, evidence_items=0, evidence_omitted=False,
                    **{f"shown_{kind}_items": 0 for kind in PROMPT_EVIDENCE_KINDS})
    messages, meta = budgeted_messages(record, tokenizer, config, ontology, max_length, training=True)
    prompt = ids(tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True))
    full = ids(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False))
    if len(full) > max_length or full[:len(prompt)] != prompt or len(full) <= len(prompt):
        raise ValueError("Invalid BDE-OP response mask or input length")
    return dict(input_ids=full, attention_mask=[1]*len(full), labels=[-100]*len(prompt)+full[len(prompt):],
                evidence_items=meta["shown_items"], evidence_omitted=meta["omitted_for_budget"],
                **{f"shown_{kind}_items": meta[f"shown_{kind}_items"] for kind in PROMPT_EVIDENCE_KINDS})


def format_evidence_generation(record, tokenizer, max_length, max_new_tokens, config, ontology, ask_cause=False):
    messages, meta = budgeted_messages(record, tokenizer, config, ontology, max_length,
                                      ask_cause=ask_cause, reserve_tokens=max_new_tokens)
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True), meta


def artifact_recipe(data_path, config, ontology):
    path = Path(data_path)
    manifest = json.loads(Path(str(path)+".manifest.json").read_text(encoding="utf-8"))
    if manifest.get("method") != "bde_op_v1" or not manifest.get("ready_for_training"):
        raise ValueError("Prepare a complete BDE-OP artifact, not historical/partial evidence")
    if manifest["config_hash"] != config.key or manifest["ontology_hash"] != (ontology.key if config.ontology else None):
        raise ValueError("BDE-OP artifact recipe does not match configuration/knowledge")
    if manifest.get("protocol") != ontology.protocol:
        raise ValueError("D1/D2 knowledge boundary mismatch")
    training = manifest.get("training_boundary", {})
    if training.get("protocol") != ontology.protocol or file_hash(training["train_source"]) != training["train_sha256"]:
        raise ValueError("The knowledge training boundary is missing or has changed")
    if file_hash(path) != manifest["output_sha256"] or file_hash(manifest["source"]) != manifest["source_sha256"]:
        raise ValueError("Original protocol or prepared artifact changed")
    return dict(version=VERSION, method="bde_op_v1", config=config.as_dict(), config_hash=config.key,
                prompt_hash=prompt_signature(), ontology=ontology.document if config.ontology else None,
                ontology_hash=ontology.key if config.ontology else None, protocol=ontology.protocol,
                training_artifact=manifest, inference_requires_process_model=True)


def check_adapter_recipe(adapter_path, config=None, ontology=None):
    path = Path(adapter_path)/"evidence_recipe.json" if adapter_path else None
    if path and not path.is_file() and re.fullmatch(r"checkpoint-\d+", Path(adapter_path).name):
        path = Path(adapter_path).parent/"evidence_recipe.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path and path.is_file() else None
    if not saved or saved.get("method") != "bde_op_v1":
        raise ValueError("Use an independently trained BDE-OP v1 adapter; old joint adapters belong to the old method")
    if (saved["config_hash"] != config.key or saved["ontology_hash"] != (ontology.key if config.ontology else None)
            or saved.get("protocol") != ontology.protocol or saved.get("prompt_hash") != prompt_signature()):
        raise ValueError("BDE-OP adapter and inference recipes differ")
    return saved

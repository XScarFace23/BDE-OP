"""Optional Qwen input adapter. The trace-only prompt remains byte-for-byte intact.

This module has no torch/transformers imports and never loads a model or KB.
"""
from copy import deepcopy
import json
from pathlib import Path
import re

from bde_op_quality import tokenize_checked
from qwen_prompts import SYSTEM_PROMPT, chat_messages, user_prompt
from process_evidence import VERSION
from process_evidence.config import EvidenceConfig
from process_evidence.ontology import Ontology
from process_evidence.pipeline import get_evidence, trace_names, validate_evidence
from process_evidence.sources import file_hash

PROMPT_EVIDENCE_KINDS = (
    "alignment_summary",
    "alignment_deviation",
    "semantic_prerequisite",
    "model_semantics",
    "semantic_mapping",
)


EVIDENCE_SYSTEM = (
    SYSTEM_PROMPT + " Process evidence describes the supplied cleaned process model. "
    "Use execution scopes and evidence reliability when judging the whole trace. "
    "Unknown evidence is inconclusive; an alignment hypothesis is not a proven cause. "
    "Model semantic metadata provides local context; prose and object associations are not hard prerequisites. "
    "A missing required activity may be named from process evidence. "
    "Give the requested label and, when requested, a concise explanation without evidence IDs."
)


def prompt_signature():
    from process_evidence.config import fingerprint
    root = Path(__file__).resolve().parent
    return fingerprint({name: file_hash(root/name) for name in ("qwen_evidence.py", "qwen_prompts.py")})


def ids(value):
    return value["input_ids"] if hasattr(value, "get") else value


def base_messages(record, training=False, ask_cause=False):
    if training:
        return chat_messages(record["trace"], record["label"], record.get("cause", ""), training=True)
    return [dict(role="system", content=SYSTEM_PROMPT),
            dict(role="user", content=user_prompt(record["trace"], ask_cause=ask_cause))]


def prompt_evidence_items(evidence, config):
    """Reserve prompt space for complementary model-semantic and graph facts.

    The persisted evidence stays complete. Only its prompt view is prioritized
    and compacted, so long traces cannot crowd every ontology item out behind a
    large list of alternative alignment deviations.
    """
    source = evidence.get("items", [])
    quotas = (("alignment_summary", 1), ("semantic_prerequisite", 2),
              ("model_semantics", 2), ("alignment_deviation", 4), ("semantic_mapping", 2))
    selected_ids = set()
    chosen = []
    for kind, limit in quotas:
        for item in source:
            if item.get("kind") == kind and item["id"] not in selected_ids:
                chosen.append(item)
                selected_ids.add(item["id"])
                if sum(value.get("kind") == kind for value in chosen) >= limit:
                    break
    for item in source:
        if len(chosen) >= config.max_evidence_items:
            break
        if item["id"] not in selected_ids:
            chosen.append(item)
            selected_ids.add(item["id"])
    chosen = chosen[:config.max_evidence_items]
    result = []
    for item in chosen:
        value = {key: item[key] for key in ("id", "kind", "status", "positions", "node_ids", "description")}
        for key in ("alignment_index", "selected_by_alignment", "constraint_id", "provenance"):
            if key in item:
                value[key] = item[key]
        if item["kind"] == "model_semantics":
            # Keep the audited full facts in the artifact; prompt text gets two
            # short, source-backed relations for this mapped activity.
            compact_facts = [{"relation": fact["relation"], "value": fact["value"][:160]}
                             for fact in item.get("facts", [])[:2]]
            prefix = "Model-local" if item["status"] == "support" else "Candidate model-local"
            positions = item.get("positions", [])
            activity_context = ("activity at trace position(s) " + ", ".join(map(str, positions))
                                if positions else "candidate process activity not observed in the trace")
            value["description"] = f"{prefix} semantic context for {activity_context}: " + json.dumps(
                compact_facts, ensure_ascii=False, separators=(",", ":"))
            value["semantic_fact_count"] = len(item.get("facts", []))
            value["semantic_fact_view_count"] = len(compact_facts)
        if config.uncertainty:
            value["reliability"] = item["reliability"]
        value["scope"] = {key: val for key, val in item["scope"].items() if key not in {"before", "after"}}
        result.append(value)
    return result


def budgeted_messages(record, tokenizer, config, ontology, max_length,
                      training=False, ask_cause=False, reserve_tokens=0):
    base = base_messages(record, training, ask_cause)

    def count(messages):
        return len(ids(tokenizer.apply_chat_template(messages, tokenize=True,
                    add_generation_prompt=not training)))

    baseline_length = count(base)
    budget = max_length - reserve_tokens
    if baseline_length > budget:
        raise ValueError("over_max_length_without_evidence: preserve the complete trace/answer and increase --max_length")
    meta = dict(shown_items=0, omitted_for_budget=False, input_tokens=baseline_length,
                evidence_tokens=0, availability="disabled")
    meta.update({f"shown_{kind}_items": 0 for kind in PROMPT_EVIDENCE_KINDS})
    if not config.ontology and not config.graph:
        return base, meta
    evidence = get_evidence(record)
    validate_evidence(record, evidence, config, ontology)
    meta["availability"] = evidence["availability"]
    items = prompt_evidence_items(evidence, config)
    while True:
        messages = deepcopy(base)
        messages[0]["content"] = EVIDENCE_SYSTEM
        payload = dict(availability=evidence["availability"], items=items)
        if config.uncertainty and evidence.get("alignment"):
            search = evidence["alignment"]
            payload["search"] = {key: search[key] for key in ("optimum_proven", "alternatives_complete", "limit_reason")}
        messages[1]["content"] += "\n<process_evidence>" + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "</process_evidence>"
        length = count(messages)
        if length <= budget and length-baseline_length <= config.max_evidence_tokens:
            meta.update(shown_items=len(items), input_tokens=length,
                        evidence_tokens=length-baseline_length,
                        omitted_for_budget=len(items) < min(len(evidence["items"]), config.max_evidence_items))
            meta.update({f"shown_{kind}_items": sum(item.get("kind") == kind for item in items)
                         for kind in PROMPT_EVIDENCE_KINDS})
            return messages, meta
        if items:
            items.pop()
        else:
            # Full trace and gold answer have priority, even for the longest row.
            meta["omitted_for_budget"] = True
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
        raise ValueError("invalid_enhanced_response_mask_or_length")
    return dict(input_ids=full, attention_mask=[1]*len(full),
                labels=[-100]*len(prompt) + full[len(prompt):],
                evidence_items=meta["shown_items"], evidence_omitted=meta["omitted_for_budget"],
                **{f"shown_{kind}_items": meta[f"shown_{kind}_items"] for kind in PROMPT_EVIDENCE_KINDS})


def format_evidence_generation(record, tokenizer, max_length, max_new_tokens,
                               config, ontology, ask_cause=False):
    messages, meta = budgeted_messages(record, tokenizer, config, ontology, max_length,
        ask_cause=ask_cause, reserve_tokens=max_new_tokens)
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True), meta


def artifact_recipe(data_path, config, ontology):
    """Verify prepared data and bind the model adapter to its exact input recipe."""
    path = Path(str(data_path) + ".manifest.json")
    if not path.is_file():
        raise FileNotFoundError(f"Missing evidence manifest: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not manifest.get("ready_for_training", False):
        raise ValueError("Partial/smoke evidence artifacts cannot be used for training or formal evaluation")
    if manifest["config_hash"] != config.key or manifest.get("ontology_hash") != (ontology.key if config.ontology else None):
        raise ValueError("Prepared data does not match this evidence recipe")
    if manifest["output_sha256"] != file_hash(data_path):
        raise ValueError("Prepared evidence data changed after validation")
    source = Path(manifest["source"])
    if not source.is_file() or file_hash(source) != manifest["source_sha256"]:
        raise ValueError("The original fixed protocol file is missing or changed")
    return dict(version=VERSION, config=config.as_dict(), config_hash=config.key,
                prompt_hash=prompt_signature(),
                ontology=ontology.document if config.ontology else None,
                ontology_hash=ontology.key if config.ontology else None,
                training_artifact=manifest,
                inference_requires_process_model=bool(config.graph or config.ontology))


def check_adapter_recipe(adapter_path, config=None, ontology=None):
    path = Path(adapter_path) / "evidence_recipe.json" if adapter_path else None
    if path and not path.is_file() and re.fullmatch(r"checkpoint-\d+", Path(adapter_path).name):
        path = Path(adapter_path).parent / "evidence_recipe.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path and path.is_file() else None
    enabled = config is not None and (config.graph or config.ontology)
    if saved and not enabled:
        raise ValueError("This adapter was trained with evidence; supply its --evidence_config and --ontology")
    if enabled and not saved:
        raise ValueError("An original trace-only adapter is not an evidence-trained adapter; train a separate enhancement adapter")
    if enabled and (saved["config_hash"] != config.key or saved["ontology_hash"] != (ontology.key if config.ontology else None)
                    or saved.get("prompt_hash") != prompt_signature()):
        raise ValueError("Adapter and inference evidence recipes differ")
    return saved


def check_output_references(text, label, record):
    """Diagnostic only: surface references and explicit structural-label conflict.

    Passing this check does not establish the truth or completeness of free text.
    It never rewrites predictions, so ROUGE and detection use the raw generation.
    """
    evidence = get_evidence(record) if record.get("process_evidence") else {}
    known = set(trace_names(record["trace"]))
    for candidates in evidence.get("mapping", []):
        known.update(item["label"] for item in candidates)
    alignment = evidence.get("alignment") or {}
    for path in alignment.get("paths", []):
        known.update(move["label"] for move in path["moves"] if move.get("label"))
    quoted = re.findall(r"'([^'\n]+)'|\"([^\"\n]+)\"", text)
    unknown = sorted({left or right for left, right in quoted} - known)
    conflict = any(item["kind"] == "alignment_summary" and item["status"] == "violation"
                   and item["reliability"] == "high_within_processed_model" and label == "normal"
                   for item in evidence.get("items", []))
    return dict(scope="surface_references_and_explicit_label_conflict_only",
                unknown_quoted_activities=unknown, label_evidence_conflict=conflict,
                full_semantic_consistency_verified=False)

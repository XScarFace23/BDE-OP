"""Gold-blind evidence preparation and independently replaceable mechanisms."""
import json

from . import VERSION
from .alignment import align
from .config import fingerprint
from .execution import ExecutionNet
from .model_ontology import ModelOntology, SCHEMA
from .ontology import Ontology
from .sources import compiler_signature


def identity(record):
    # Deliberately exclude label, cause, raw_cause and anomaly injection metadata.
    return {key: record.get(key) for key in ("source_dataset", "original_model_id", "model_id", "group_id", "trace")}


def get_evidence(record):
    value = record.get("process_evidence")
    # Persist as JSON text to avoid Arrow creating a column for every dynamic
    # process-node/loop ID when Hugging Face datasets reads enhanced records.
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("Missing or invalid process_evidence")
    return value


def trace_names(trace):
    if not isinstance(trace, str) or not trace.strip():
        raise ValueError("Trace must be a nonempty string")
    value = trace.strip()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    names = [name.strip() for name in value.split(",")]
    if not all(names):
        raise ValueError("Empty event in comma-separated trace")
    return names


class EvidencePipeline:
    def __init__(self, config, catalog=None, ontology=None):
        self.config = config
        self.catalog = catalog
        self.ontology = ontology or Ontology()
        self.compiler_hash = compiler_signature()
        self._models = {}

    def prepare(self, record):
        config = self.config
        evidence = dict(version=VERSION, input_hash=fingerprint(identity(record)),
            config_hash=config.key, ontology_hash=self.ontology.key if config.ontology else None,
            availability="disabled", items=[], mapping=[], alignment=None, provenance=None,
            model_semantics=None)
        if not config.ontology and not config.graph:
            return evidence
        names = trace_names(record["trace"])
        evidence["availability"] = "no_model"
        model = self.catalog.get(record.get("source_dataset"), record.get("original_model_id")) if self.catalog else None
        if config.ontology:
            evidence["items"].extend(self.ontology.rule_evidence(names, record.get("model_id")))
        if model and model["status"] != "matched":
            evidence["availability"] = model["status"]
        elif model and model["compile_status"] != "ok":
            evidence["availability"] = "model_" + model["compile_status"]
        elif model and json.loads(model["provenance"]).get("compiler_code_hash") != self.compiler_hash:
            evidence["availability"] = "stale_compiled_model"
        elif model:
            if model["raw_hash"] != record.get("group_id"):
                evidence["availability"] = "group_mismatch"
            else:
                provenance = json.loads(model["provenance"])
                key = (model["source"], model["original_id"])
                if key not in self._models:
                    # Bound retained nets when processing many distinct processes.
                    if len(self._models) >= 128:
                        self._models.clear()
                    net = ExecutionNet(json.loads(model["tree"]))
                    context, context_status = None, None
                    if config.ontology and config.model_context:
                        context_status = dict(schema=SCHEMA, status="no_raw_metadata")
                        if model.get("payload"):
                            try:
                                context = ModelOntology(model)
                                context_status.update(status="available", facts=sum(len(values) for values in context.facts.values()))
                            except (ValueError, KeyError, TypeError, SyntaxError) as exc:
                                context_status.update(status="parse_error", error=f"{type(exc).__name__}: {exc}")
                    self._models[key] = net, context, context_status
                net, context, context_status = self._models[key]
                evidence["model_semantics"] = context_status
                if any("," in activity["label"] for activity in net.activities):
                    # The fixed comma-only serialization cannot distinguish a
                    # comma inside an activity from an event delimiter.
                    evidence.update(availability="ambiguous_activity_delimiter", items=[])
                    return evidence
                evidence["availability"] = "available"
                evidence["provenance"] = provenance
                mapping, truncated = [], False
                for name in names:
                    matches, cut = self.ontology.candidates(name, net.activities, config, record.get("model_id"))
                    mapping.append(matches)
                    truncated |= cut
                evidence["mapping"] = mapping
                if config.ontology:
                    for index, matches in enumerate(mapping):
                        if any(m["basis"] != "exact" for m in matches) or len(matches) > 1:
                            evidence["items"].append(dict(kind="semantic_mapping", status="ambiguous" if len(matches) != 1 else "support",
                                positions=[index+1], node_ids=[m["node_id"] for m in matches],
                                scope={"kind": "activity_mapping"}, reliability="conditional",
                                description=f"Activity {names[index]!r} has candidate process activities: " + ", ".join(repr(m["label"]) for m in matches)))
                if config.graph:
                    result = align(net, mapping, config)
                    evidence["alignment"] = result
                    for item in evidence["items"]:
                        if item["kind"] == "semantic_mapping":
                            item["selected_by_alignment"] = [
                                dict(alignment_index=path_number, node_id=match["node_id"])
                                for path_number, path in enumerate(result["paths"])
                                for match in path["matches"] if match["position"] in item["positions"]]
                    optimum = result["optimum"]
                    exact_mapping = all(candidates and all(m["basis"] == "exact" for m in candidates) for candidates in mapping)
                    reliability = "high_within_processed_model" if result["optimum_proven"] and exact_mapping and not truncated else "conditional"
                    status = "unknown" if optimum is None else "support" if optimum[0] == 0 else "violation"
                    if status == "unknown":
                        description = "No completed alignment within the search budget; this does not establish an anomaly."
                    elif status == "support":
                        description = "A complete replay exists under the supplied activity mappings and cleaned process model."
                    else:
                        description = f"Every replay under the supplied mappings needs at least {optimum[0]} log/model deviations."
                    evidence["items"].insert(0, dict(kind="alignment_summary", status=status,
                        positions=[], node_ids=[], scope={"kind": "complete_execution"},
                        reliability=reliability, description=description))
                    for path_number, path in enumerate(result["paths"]):
                        for move in path["moves"]:
                            if move["kind"] not in {"model", "log"}:
                                continue
                            position = move["position"]
                            description = (f"Possible unexecuted model activity {move['label']!r} before trace position {position}."
                                           if move["kind"] == "model" else f"Trace activity {names[position-1]!r} at position {position} is unmatched in this alignment.")
                            evidence["items"].append(dict(kind="alignment_deviation", status="hypothesis",
                                positions=[position] if position <= len(names) else [],
                                node_ids=[move["node_id"]] if move.get("node_id") else [],
                                scope=dict(kind="execution_state", branch_context=move["scope"],
                                    loop_rounds=move.get("loop_rounds", {})),
                                reliability="conditional", alignment_index=path_number,
                                description=description))
                    evidence["candidate_list_truncated"] = truncated
                if context is not None:
                    evidence["items"].extend(context.evidence(net.activities, provenance.get("raw_node_candidates", {}), mapping, evidence["alignment"]))
        priority = {"alignment_summary": 0, "semantic_prerequisite": 1, "alignment_deviation": 2, "model_semantics": 3, "semantic_mapping": 4}
        evidence["items"].sort(key=lambda item: priority[item["kind"]])
        for number, item in enumerate(evidence["items"], 1):
            item["id"] = f"E{number}"
            item["source_node_candidates"] = sorted({raw_id for node_id in item["node_ids"]
                for raw_id in (evidence.get("provenance") or {}).get("raw_node_candidates", {}).get(node_id, [])})
        return evidence


def validate_evidence(record, evidence, config, ontology):
    if evidence.get("version") != VERSION or evidence.get("input_hash") != fingerprint(identity(record)):
        raise ValueError("Evidence version/input mismatch; rebuild the evidence artifact")
    if evidence.get("config_hash") != config.key:
        raise ValueError("Evidence/config mismatch; rebuild for this ablation")
    expected = ontology.key if config.ontology else None
    if evidence.get("ontology_hash") != expected:
        raise ValueError("Evidence/ontology mismatch")


def compact_items(evidence, config):
    items = []
    for item in evidence["items"][:config.max_evidence_items]:
        value = {key: item[key] for key in ("id", "kind", "status", "positions", "node_ids", "description")}
        for key in ("alignment_index", "selected_by_alignment", "constraint_id", "provenance"):
            if key in item:
                value[key] = item[key]
        if config.uncertainty:
            value["reliability"] = item["reliability"]
        # Scope is part of the evidence, not an uncertainty feature to ablate away.
        scope = item["scope"]
        value["scope"] = {k: v for k, v in scope.items() if k not in {"before", "after"}}
        items.append(value)
    return items

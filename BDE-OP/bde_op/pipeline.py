"""Trace-wide execution evidence plus revision-scoped semantic instances."""
from process_evidence.config import fingerprint
from process_evidence.pipeline import EvidencePipeline, identity, trace_names

from . import VERSION
from .knowledge import Knowledge, model_scope
from .semantics import LocalOntology


class BdeOpPipeline:
    def __init__(self, config, catalog=None, ontology=None):
        self.config = config
        self.catalog = catalog
        self.ontology = ontology or Knowledge()
        self._models = {}
        self._local = {}

    def prepare(self, record):
        # Strip supervision even in serial preparation, not merely in workers.
        record = identity(record)
        bound = self.ontology.bind(record, self.config)
        pipeline = EvidencePipeline(self.config, self.catalog, bound)
        pipeline._models = self._models
        evidence = pipeline.prepare(record)
        evidence.update(version=VERSION, method="bde_op_v1", ontology_hash=self.ontology.key if self.config.ontology else None,
                        model_scope=model_scope(record), knowledge_protocol=self.ontology.protocol)
        if self.config.ontology and self.config.model_context and evidence["availability"] == "available":
            model = self.catalog.get(record["source_dataset"], record["original_model_id"])
            key = fingerprint(model_scope(record))
            if key not in self._local:
                if len(self._local) >= 128:
                    self._local.clear()
                try:
                    self._local[key] = LocalOntology(model, record)
                except (ValueError, KeyError, TypeError, SyntaxError):
                    self._local[key] = None  # Parser status remains explicit in legacy evidence.
            context = self._local[key]
            if context is not None:
                context.scope_evidence(evidence["items"])
                evidence["model_semantics"].update(schema=context.schema["version"], model_scope=context.scope,
                                                   namespace=context.namespace)
        for position, candidates in enumerate(evidence["mapping"], 1):
            for candidate in candidates:
                if candidate["basis"] == "ontology_alias":
                    candidate["provenance"] = [bound.concepts[cid]["provenance"] for cid in candidate["concepts"]]
            for item in evidence["items"]:
                if item["kind"] == "semantic_mapping" and item["positions"] == [position]:
                    item["provenance"] = dict(model_scope=model_scope(record),
                        mapping_bases=sorted({c["basis"] for c in candidates}),
                        reviewed_concepts=[dict(id=cid, provenance=bound.concepts[cid]["provenance"])
                                           for cid in sorted({cid for c in candidates for cid in c["concepts"]})])
        for item in evidence["items"]:
            item["scope"].setdefault("model_scope", model_scope(record))
        return evidence


def validate_evidence(record, evidence, config, ontology):
    if evidence.get("version") != VERSION or evidence.get("method") != "bde_op_v1":
        raise ValueError("Use newly prepared BDE-OP artifacts; historical evidence is not BDE-OP v1")
    if evidence.get("input_hash") != fingerprint(identity(record)):
        raise ValueError("Evidence/input mismatch")
    if evidence.get("config_hash") != config.key:
        raise ValueError("Evidence/config mismatch; prepare a separate ablation artifact")
    if evidence.get("ontology_hash") != (ontology.key if config.ontology else None):
        raise ValueError("Evidence/reviewed-knowledge mismatch")
    if evidence.get("model_scope") != model_scope(record) or evidence.get("knowledge_protocol") != ontology.protocol:
        raise ValueError("Evidence model revision/protocol mismatch")
    names = trace_names(record["trace"])
    mapping = evidence.get("mapping", [])
    if evidence.get("availability") == "available" and len(mapping) != len(names):
        raise ValueError("Mapping must account for the complete trace")
    if not config.graph and evidence.get("alignment") is not None:
        raise ValueError("Graph-disabled evidence cannot contain alignment results")
    if not config.ontology and any(v["kind"] in {"model_semantics", "semantic_mapping", "semantic_prerequisite"}
                                   for v in evidence.get("items", [])):
        raise ValueError("Graph-only artifacts cannot contain semantic evidence")
    for path in (evidence.get("alignment") or {}).get("paths", []):
        consumed = []
        for match in path.get("matches", []):
            position = match.get("position")
            if type(position) is not int or not 1 <= position <= len(names):
                raise ValueError("Alignment match outside trace")
            if not any(v["node_id"] == match["node_id"] and v["basis"] == match["basis"] for v in mapping[position-1]):
                raise ValueError("Selected alignment match absent from candidates")
            active = {scope.split("/loop:", 1)[0] for scope in match["scope"] if "/loop:" in scope}
            if set(match["loop_rounds"]) != active or any(type(v) is not int or v < 1 for v in match["loop_rounds"].values()):
                raise ValueError("Invalid loop execution scope")
            consumed.append(position)
        for move in path.get("moves", []):
            if move.get("kind") not in {"log", "model"} or type(move.get("position")) is not int:
                raise ValueError("Invalid alignment deviation")
            if not 1 <= move["position"] <= len(names)+1:
                raise ValueError("Deviation outside complete trace")
            if move["kind"] == "log":
                consumed.append(move["position"])
        if sorted(consumed) != list(range(1, len(names)+1)):
            raise ValueError("Each event must be consumed exactly once per alignment")
    for item in evidence.get("items", []):
        if item.get("scope", {}).get("model_scope") != model_scope(record):
            raise ValueError("Evidence item crosses model scope")
        for fact in item.get("facts", []):
            if fact.get("model_scope") != model_scope(record):
                raise ValueError("Semantic fact crosses model revision scope")

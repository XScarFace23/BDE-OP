"""Reviewed, revision-scoped knowledge; candidate text never creates an assertion."""
from dataclasses import replace
import json
from pathlib import Path

from process_evidence.config import fingerprint
from process_evidence.ontology import Ontology


def model_scope(record):
    return dict(source_dataset=record["source_dataset"],
                original_model_id=str(record["original_model_id"]), raw_hash=record["group_id"])


def scope_key(scope):
    keys = ("source_dataset", "original_model_id", "raw_hash")
    if set(scope) != set(keys) or not all(isinstance(scope[k], str) and scope[k] for k in keys):
        raise ValueError("Knowledge needs source, original model ID and content hash scopes")
    return tuple(scope[k] for k in keys)


class Knowledge:
    def __init__(self, document=None):
        self.document = document if document is not None else dict(version=1, protocol="D1", concepts=[], constraints=[])
        if self.document.get("version") != 1 or self.document.get("protocol") not in {"D1", "D2"}:
            raise ValueError("Knowledge must declare version 1 and its D1 or D2 training boundary")
        self.protocol = self.document["protocol"]
        self.concepts = {}
        self.constraints = self.document.get("constraints", [])
        for concept in self.document.get("concepts", []):
            self._validate_entry(concept)
            cid = concept.get("id")
            if not isinstance(cid, str) or not cid or cid in self.concepts:
                raise ValueError("Concepts need unique nonempty IDs")
            if not isinstance(concept.get("label"), str) or not concept["label"].strip():
                raise ValueError("Concept label is required")
            aliases = concept.get("aliases", [])
            if not isinstance(aliases, list) or not all(isinstance(v, str) and v.strip() for v in aliases):
                raise ValueError("Aliases must be reviewed, nonempty strings")
            self.concepts[cid] = concept
        seen = set()
        for rule in self.constraints:
            self._validate_entry(rule)
            if (not isinstance(rule.get("id"), str) or not rule["id"] or rule["id"] in seen
                    or rule.get("kind") != "requires_before" or rule.get("scope") != "trace"
                    or rule.get("before") not in self.concepts or rule.get("after") not in self.concepts):
                raise ValueError("Only unique, reviewed trace-wide requires_before rules are supported")
            if rule["before"] == rule["after"]:
                raise ValueError("A concept cannot require an earlier occurrence of itself in this rule interface")
            scopes = {scope_key(v) for v in rule["models"]}
            for cid in (rule["before"], rule["after"]):
                if not scopes <= {scope_key(v) for v in self.concepts[cid]["models"]}:
                    raise ValueError("Rule scopes must be covered by both referenced concepts")
            seen.add(rule["id"])

    @staticmethod
    def _validate_entry(entry):
        if not isinstance(entry.get("models"), list) or not entry["models"]:
            raise ValueError("Every concept/rule must have explicit process revision scopes")
        for scope in entry["models"]:
            scope_key(scope)
        proof = entry.get("provenance", {})
        if (not isinstance(proof, dict) or proof.get("review_status") != "approved"
                or proof.get("kind") not in {"training_review", "bpmn_metadata", "independent_specification"}
                or not all(isinstance(proof.get(k), str) and proof[k].strip()
                           for k in ("source", "locator", "reviewed_by"))):
            raise ValueError("Knowledge needs approved provenance, source, locator and reviewer; drafts cannot be loaded")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    @property
    def key(self):
        return fingerprint(self.document)

    def validate_training_boundary(self, allowed_scopes):
        """Training-derived assertions may only use their own protocol's train models.

        Approved source-model metadata is per-instance input. Independent
        specifications are declared external inputs, not learned test knowledge.
        Human review and the truth of a source document cannot be automated here.
        """
        allowed = {scope_key(v) for v in allowed_scopes}
        for entry in [*self.concepts.values(), *self.constraints]:
            if entry["provenance"]["kind"] == "training_review":
                if not {scope_key(v) for v in entry["models"]} <= allowed:
                    raise ValueError("Training-derived knowledge crosses its declared protocol training boundary")

    def bind(self, record, config):
        key = scope_key(model_scope(record))
        concepts = []
        for value in self.concepts.values():
            if key in {scope_key(v) for v in value["models"]}:
                concepts.append(dict(value, models=[record["model_id"]],
                                     aliases=value.get("aliases", []) if config.reviewed_aliases else []))
        ids = {v["id"] for v in concepts}
        rules = [dict(v, models=[record["model_id"]]) for v in self.constraints
                 if config.local_rules and key in {scope_key(s) for s in v["models"]}
                 and v["before"] in ids and v["after"] in ids]
        return BoundKnowledge(dict(version=1, concepts=concepts, constraints=rules), config)


class BoundKnowledge(Ontology):
    def __init__(self, document, config):
        super().__init__(document)
        self.config = config

    def candidates(self, label, activities, config, model_id=None):
        # Leave lexical hypotheses available as an explicit ablation, never aliases.
        config = config if config.lexical_candidates else replace(config, similarity_threshold=1.0)
        values, truncated = super().candidates(label, activities, config, model_id)
        if not config.lexical_candidates:
            values = [v for v in values if v["basis"] != "lexical_candidate"]
        return values, truncated

    def rule_evidence(self, names, model_id):
        membership = [self.concept_ids(name, model_id) for name in names]
        items = []
        for rule in self.constraints:
            certain, possible = [], []
            for index, concepts in enumerate(membership, 1):
                if rule["after"] in concepts:
                    status = ("ambiguous" if len(concepts) != 1 else "support" if certain
                              else "ambiguous" if possible else "violation")
                    items.append(dict(kind="semantic_prerequisite", status=status, positions=[index], node_ids=[],
                        scope=dict(kind="trace", prior_positions=certain + possible), reliability="conditional",
                        constraint_id=rule["id"], provenance=rule["provenance"],
                        description=f"Reviewed trace-wide prerequisite: {self.concepts[rule['after']]['label']!r} requires an earlier {self.concepts[rule['before']]['label']!r}; assessment={status}."))
                if concepts == {rule["before"]}:
                    certain.append(index)
                elif rule["before"] in concepts:
                    possible.append(index)
        return items

"""Small, replaceable ontology adapter; no downloaded KB or invented synonyms.

Concepts and aliases must be supplied with provenance. Lexical similarity creates
uncertain candidates, never a new ontology assertion or a hard equivalence.
"""
import json
import re
import unicodedata
from pathlib import Path

from .config import fingerprint


def normalize(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


class Ontology:
    def __init__(self, document=None):
        self.document = document or {"version": 1, "concepts": [], "constraints": []}
        self.aliases = {}
        self.concepts = {}
        for concept in self.document.get("concepts", []):
            cid = concept["id"]
            if cid in self.concepts or not concept.get("provenance"):
                raise ValueError("Ontology concepts need unique IDs and provenance")
            if "models" in concept and (not isinstance(concept["models"], list) or not concept["models"]
                                        or not all(isinstance(value, str) and value for value in concept["models"])):
                raise ValueError("Optional concept model scope must be a nonempty list of model IDs")
            self.concepts[cid] = concept
            for label in [concept["label"], *concept.get("aliases", [])]:
                key = normalize(label)
                if not key:
                    raise ValueError("Empty ontology alias")
                self.aliases.setdefault(key, set()).add(cid)
        self.constraints = self.document.get("constraints", [])
        ids = set()
        for rule in self.constraints:
            if (rule["id"] in ids or rule.get("kind") != "requires_before"
                    or rule.get("scope") != "trace" or not rule.get("provenance")
                    or not rule.get("models")
                    or rule.get("before") not in self.concepts
                    or rule.get("after") not in self.concepts):
                raise ValueError("Rules require unique IDs, concepts, model scope and provenance")
            ids.add(rule["id"])

    @classmethod
    def load(cls, path=None):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")) if path else None)

    @property
    def key(self):
        return fingerprint(self.document)

    def concept_ids(self, label, model_id=None):
        return {cid for cid in self.aliases.get(normalize(label), set())
                if "models" not in self.concepts[cid] or model_id in self.concepts[cid]["models"]}

    def candidates(self, label, activities, config, model_id=None):
        if not config.ontology:
            exact = [dict(node_id=node["id"], label=node["label"], score=1.0,
                          basis="exact", concepts=[])
                     for node in activities if node["label"] == label]
            exact.sort(key=lambda value: value["node_id"])
            if not config.multiple_mappings:
                return exact[:1], len(exact) > 1
            return exact, False
        result = []
        norm = normalize(label)
        concepts = self.concept_ids(label, model_id) if config.ontology else set()
        words = set(norm.split())
        for node in activities:
            name = node["label"]
            score, basis = 0.0, ""
            if label == name:
                score, basis = 1.0, "exact"
            elif config.ontology and norm == normalize(name):
                score, basis = 0.99, "normalized"
            elif config.ontology and concepts & self.concept_ids(name, model_id):
                score, basis = 0.97, "ontology_alias"
            elif config.ontology:
                other = set(normalize(name).split())
                overlap = 2 * len(words & other) / max(1, len(words) + len(other))
                if overlap >= config.similarity_threshold:
                    score, basis = overlap * 0.95, "lexical_candidate"
            if score:
                result.append(dict(node_id=node["id"], label=name, score=round(score, 5),
                                   basis=basis, concepts=sorted(concepts & self.concept_ids(name, model_id))))
        result.sort(key=lambda x: (-x["score"], x["node_id"]))
        # All exact matches are necessary for complete structural conformance.
        exact = [item for item in result if item["basis"] == "exact"]
        if not config.multiple_mappings:
            return result[:1], len(result) > 1
        selected = exact + [item for item in result if item["basis"] != "exact"][:config.max_candidates]
        return selected, len(selected) < len(result)

    def rule_evidence(self, names, model_id):
        """Only explicitly curated trace-wide prerequisites; not inferred XOR rules."""
        membership = [self.concept_ids(name, model_id) for name in names]
        result = []
        for rule in self.constraints:
            if model_id not in rule["models"]:
                continue
            seen_before = False
            possible_before = False
            for index, concepts in enumerate(membership):
                # Ambiguous concept identification cannot establish a violation.
                if rule["after"] in concepts and not seen_before:
                    result.append(dict(kind="semantic_prerequisite", status="violation" if len(concepts) == 1 and not possible_before else "ambiguous",
                        positions=[index + 1], node_ids=[], scope={"kind": "trace"},
                        reliability="conditional", constraint_id=rule["id"],
                        provenance=rule["provenance"],
                        description=f"{self.concepts[rule['after']]['label']} requires an earlier {self.concepts[rule['before']]['label']} under the curated trace-wide rule."))
                if concepts == {rule["before"]}:
                    seen_before = True
                elif rule["before"] in concepts:
                    possible_before = True
        return result

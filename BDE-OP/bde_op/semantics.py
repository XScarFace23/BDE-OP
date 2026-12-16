"""Typed, model-revision-scoped instances built from explicit BPMN facts."""
import json

from process_evidence.config import fingerprint
from process_evidence.model_ontology import ModelOntology

from .config import SCHEMA_PATH
from .knowledge import model_scope


class LocalOntology:
    def __init__(self, model, record):
        self.scope = model_scope(record)
        if model["source"] != self.scope["source_dataset"] or model["raw_hash"] != self.scope["raw_hash"]:
            raise ValueError("Source model and requested ontology revision differ")
        if str(model["original_id"]) != self.scope["original_model_id"]:
            raise ValueError("Source model identity differs")
        self.schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        self.context = ModelOntology(model)
        self.namespace = "P:" + fingerprint(self.scope)[:24]

    def instance_id(self, raw_id, entity_type="Activity"):
        # Documentation can share its source element ID with the Activity.
        # Typed identities prevent the document entity from replacing the task.
        return self.namespace + ":" + entity_type + ":" + str(raw_id)

    def scope_evidence(self, items):
        for item in items:
            if item["kind"] != "model_semantics":
                continue
            item["schema"] = self.schema["version"]
            item["scope"].update(self.scope)
            item["provenance"].update(self.scope)
            for fact in item["facts"]:
                relation = self.schema["relations"].get(fact["relation"])
                if relation is None or fact["object_type"] != relation["range"]:
                    raise ValueError("Fact does not satisfy the shared ontology domain/range")
                fact.update(id="F:"+fingerprint([self.scope, fact["subject"], fact["relation"], fact["object_id"], fact["value"], fact["source_element"]])[:24],
                            subject_type="Activity", subject_instance=self.instance_id(fact["subject"]),
                            object_instance=self.instance_id(fact["object_id"], fact["object_type"]), model_scope=self.scope,
                            interpretation="explicit_model_metadata_only")
        return items

    def document(self, activities, raw_candidates):
        """Auditable ABox: repeated labels stay separate raw instances.

        Cleaned-to-raw identity may be ambiguous; retain every raw candidate.
        Never copy contextual facts between equal labels in different models.
        """
        entities, facts = {}, []
        bindings = []
        for activity in activities:
            candidates = raw_candidates.get(activity["id"], [])
            bindings.append(dict(node_id=activity["id"], raw_node_candidates=candidates,
                                 raw_identity_unique=len(candidates) == 1))
            for raw_id in candidates:
                node = self.context.nodes.get(raw_id)
                if node is None:
                    continue
                entities[self.instance_id(raw_id)] = dict(type="Activity", raw_id=raw_id, label=node["label"])
                for fact in self.context.facts.get(raw_id, []):
                    scoped = dict(fact)
                    self.scope_evidence([dict(kind="model_semantics", scope={}, provenance={}, facts=[scoped])])
                    facts.append(scoped)
                    entities[scoped["object_instance"]] = dict(type=fact["object_type"], raw_id=fact["object_id"], label=fact["value"])
        facts = list({v["id"]: v for v in facts}.values())
        return dict(schema=self.schema, model_scope=self.scope, namespace=self.namespace,
                    entities=entities, facts=facts, execution_bindings=bindings,
                    unresolved_glossary_references=True, inferred_business_rules=False)

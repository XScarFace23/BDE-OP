"""Explicit semantic provenance, scope isolation and module ablations."""
import json
import unittest
from unittest.mock import patch

from process_evidence.config import EvidenceConfig
from process_evidence.model_ontology import ModelOntology
from process_evidence.ontology import Ontology
from process_evidence.pipeline import EvidencePipeline, compact_items
from process_evidence.sources import compiler_signature
from qwen_evidence import prompt_evidence_items


def shape(key, kind, name="", children=None, outgoing=None, **props):
    return dict(resourceId=key, stencil=dict(id=kind), properties=dict(name=name, **props),
                childShapes=children or [], outgoing=[dict(resourceId=value) for value in outgoing or []])


def payload():
    task = shape("approve", "Task", "Approve request", outgoing=["association"],
                 documentation="<p>Review the submitted request.</p>", name_glossary="/glossary/approved-request")
    lane = shape("lane", "Lane", "Review team", children=[task])
    return shape("root", "BPMNDiagram", children=[shape("pool", "Pool", "Company", children=[lane]),
        shape("object", "DataObject", "Request form"),
        shape("association", "Association_Unidirectional", outgoing=["object"])])


def raw_model(value=None):
    return dict(source="BPMAI", raw_hash="group", payload=json.dumps(value or payload()))


class Catalog:
    def __init__(self, value=None):
        self.value = dict(raw_model(value), status="matched", original_id="one", compile_status="ok",
            tree=json.dumps(dict(label="approve request")), provenance=json.dumps(dict(
                compiler_code_hash=compiler_signature(), raw_node_candidates={"tree:0": ["approve"]})))

    def get(self, *args):
        return self.value


def record():
    return dict(source_dataset="BPMAI", original_model_id="one", model_id="model", group_id="group",
                trace="[approve request]", label="normal", cause="", raw_cause="")


class ModelOntologyTests(unittest.TestCase):
    def test_prompt_reserves_graph_and_model_semantic_evidence(self):
        config = EvidenceConfig(max_evidence_items=12)

        def item(number, kind, node_id=None, positions=None):
            value = dict(id=f"E{number}", kind=kind, status="hypothesis", positions=positions or [],
                         node_ids=[node_id] if node_id else [], description=f"Evidence {number}",
                         scope={"kind": "test"}, reliability="conditional")
            if kind == "model_semantics":
                value.update(description="Model-local semantic context for activity 'Approve: director': []",
                             facts=[dict(relation="in_lane", value="Finance")])
            return value

        evidence = dict(
            items=[item(1, "alignment_summary")]
                  + [item(number, "alignment_deviation", positions=[number]) for number in range(2, 9)]
                  + [item(9, "model_semantics", "tree:0", [1]),
                     item(10, "model_semantics", "tree:1", [2])],
            mapping=[[dict(node_id="tree:0", label="Approve: director", basis="exact")],
                     [dict(node_id="tree:1", label="Check: manager", basis="exact")]],
        )

        selected = prompt_evidence_items(evidence, config)
        kinds = [value["kind"] for value in selected]
        self.assertEqual(kinds.count("model_semantics"), 2)
        self.assertGreaterEqual(kinds.count("alignment_deviation"), 4)
        self.assertIn('activity at trace position(s) 1', next(
            value["description"] for value in selected if value["kind"] == "model_semantics"))
        self.assertNotIn("Approve", next(
            value["description"] for value in selected if value["kind"] == "model_semantics"))

    def test_json_explicit_lane_object_and_documentation(self):
        ontology = ModelOntology(raw_model())
        facts = ontology.facts["approve"]
        self.assertEqual({item["relation"] for item in facts},
                         {"in_lane", "in_participant", "associated_object", "has_documentation", "glossary_reference"})
        self.assertEqual(next(item["value"] for item in facts if item["relation"] == "has_documentation"),
                         "Review the submitted request.")
        self.assertTrue(all(item["source_element"] for item in facts))
        self.assertFalse(any(item["relation"] in {"requires_before", "produces", "consumes"} for item in facts))

    def test_xml_explicit_lane_reference_and_input_data_association(self):
        xml = '''<definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL">
          <collaboration id="c"><participant id="pool" name="Company" processRef="p"/></collaboration>
          <process id="p"><laneSet id="ls"><lane id="lane" name="Review team"><flowNodeRef>a</flowNodeRef></lane></laneSet>
          <task id="a" name="approve"><documentation>Check the form.</documentation>
          <dataInputAssociation id="link"><sourceRef>ref</sourceRef></dataInputAssociation></task>
          <dataObject id="object" name="Request form"/><dataObjectReference id="ref" dataObjectRef="object"/>
          <textAnnotation id="note"><text>Use the signed copy.</text></textAnnotation>
          <association id="annotation-link" sourceRef="a" targetRef="note"/></process></definitions>'''
        ontology = ModelOntology(dict(source="FBPM", raw_hash="group", payload=json.dumps(xml)))
        relations = {item["relation"]: item["value"] for item in ontology.facts["a"]}
        self.assertEqual(relations, dict(in_lane="Review team", in_participant="Company",
            associated_object="Request form", has_documentation="Check the form.", has_annotation="Use the signed copy."))

    def test_duplicate_names_keep_distinct_provenance_and_uncertainty(self):
        value = shape("root", "BPMNDiagram", children=[
            shape("one", "Task", "Approve", documentation="First department."),
            shape("two", "Task", "Approve", documentation="Second department.")])
        context = ModelOntology(raw_model(value))
        items = context.evidence([dict(id="tree:0", label="approve")], {"tree:0": ["one", "two"]},
            [[dict(node_id="tree:0", basis="exact")]])
        self.assertEqual(items[0]["status"], "hypothesis")
        self.assertEqual({fact["subject"] for fact in items[0]["facts"]}, {"one", "two"})

    def test_missing_model_activity_can_carry_semantics_as_hypothesis(self):
        items = ModelOntology(raw_model()).evidence([dict(id="tree:0", label="approve request")],
            {"tree:0": ["approve"]}, [], dict(paths=[dict(moves=[dict(kind="model", node_id="tree:0", position=1)])]))
        self.assertEqual(items[0]["positions"], [])
        self.assertEqual(items[0]["status"], "hypothesis")

    def test_graph_only_and_context_ablation_never_parse_model_metadata(self):
        for config in (EvidenceConfig(ontology=False), EvidenceConfig(model_context=False)):
            with patch("process_evidence.pipeline.ModelOntology", side_effect=AssertionError("disabled parser called")):
                evidence = EvidencePipeline(config, Catalog()).prepare(record())
            self.assertFalse(any(item["kind"] == "model_semantics" for item in evidence["items"]))
            self.assertIsNone(evidence["model_semantics"])

    def test_ontology_only_adds_context_without_graph_alignment(self):
        evidence = EvidencePipeline(EvidenceConfig(graph=False), Catalog()).prepare(record())
        self.assertIsNone(evidence["alignment"])
        self.assertTrue(any(item["kind"] == "model_semantics" for item in compact_items(evidence, EvidenceConfig(graph=False))))

    def test_bad_metadata_is_explicit_and_does_not_invent_evidence(self):
        catalog = Catalog()
        catalog.value["payload"] = "invalid JSON"
        evidence = EvidencePipeline(EvidenceConfig(), catalog).prepare(record())
        self.assertEqual(evidence["model_semantics"]["status"], "parse_error")
        self.assertEqual(evidence["alignment"]["optimum"][0], 0)
        self.assertFalse(any(item["kind"] == "model_semantics" for item in evidence["items"]))

    def test_explicit_context_ignores_labels_causes_and_injection_metadata(self):
        pipeline = EvidencePipeline(EvidenceConfig(graph=False), Catalog())
        original = pipeline.prepare(record())
        changed = pipeline.prepare(dict(record(), label="anomalous", cause="PRIVATE GOLD", raw_cause="INJECTION"))
        self.assertEqual(original, changed)

    def test_domain_aliases_respect_model_scope(self):
        ontology = Ontology(dict(concepts=[dict(id="approve", label="approve request", aliases=["authorize request"],
            provenance="test specification", models=["one"])]))
        activities = [dict(id="a", label="approve request")]
        self.assertEqual(ontology.candidates("authorize request", activities, EvidenceConfig(), "one")[0][0]["basis"], "ontology_alias")
        self.assertEqual(ontology.candidates("authorize request", activities, EvidenceConfig(), "other")[0], [])
        self.assertEqual(ontology.concept_ids("approve request"), set())


if __name__ == "__main__":
    unittest.main()

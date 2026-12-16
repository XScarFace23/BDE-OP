"""Mechanism tests: legal concurrency/loops, ambiguity, gold blindness and budgets.

No model weights, GPU inference, training, downloads, or corpus generation.
"""
from dataclasses import replace
import json
import itertools
from pathlib import Path
import tempfile
import unittest

from bde_op_quality import tokenize_checked
from process_evidence.alignment import align
from process_evidence.config import EvidenceConfig, fingerprint
from process_evidence.execution import ExecutionNet
from process_evidence.ontology import Ontology
from process_evidence.pipeline import EvidencePipeline, identity, validate_evidence
from process_evidence.sources import Catalog, compiler_signature, compile_model, index_sources
from qwen_evidence import (base_messages, budgeted_messages, check_adapter_recipe,
                           check_output_references, prompt_signature, tokenize_evidence)


def leaf(name):
    return {"label": name}


def node(operator, *children):
    return {"operator": operator, "children": list(children)}


def replay(tree, names, config=None, ontology=None):
    config = config or EvidenceConfig(ontology=False)
    ontology = ontology or Ontology()
    net = ExecutionNet(tree)
    candidates = [ontology.candidates(name, net.activities, config)[0] for name in names]
    return align(net, candidates, config)


class TextTokenizer:
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        text = "".join("<" + message["role"] + ">" + message["content"] for message in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return [ord(char) for char in text] if tokenize else text


class MemoryCatalog:
    def __init__(self, tree):
        self.value = dict(source="toy", original_id="one", status="matched", raw_hash="group",
            compile_status="ok", tree=json.dumps(tree), provenance=json.dumps(dict(raw_node_candidates={}, compiler_code_hash=compiler_signature())))

    def get(self, source, original):
        return self.value


def record():
    return dict(trace="[receive request,approve request]", label="normal", cause="", raw_cause="",
                source_dataset="toy", original_model_id="one", model_id="model", group_id="group")


class ExecutionTests(unittest.TestCase):
    def test_sequence_insert_skip_and_order(self):
        tree = node("sequence", leaf("a"), leaf("b"), leaf("c"))
        self.assertEqual(replay(tree, ["a", "b", "c"])["optimum"][0], 0)
        self.assertEqual(replay(tree, ["a", "c"])["optimum"][0], 1)
        self.assertEqual(replay(tree, ["a", "other", "b", "c"])["optimum"][0], 1)
        self.assertGreater(replay(tree, ["b", "a", "c"])["optimum"][0], 0)

    def test_parallel_interleavings_and_join_requirement(self):
        tree = node("sequence", node("parallel", node("sequence", leaf("a"), leaf("b")), leaf("c")), leaf("d"))
        for names in (["a", "b", "c", "d"], ["a", "c", "b", "d"], ["c", "a", "b", "d"]):
            self.assertEqual(replay(tree, names)["optimum"][0], 0)
        self.assertGreater(replay(tree, ["a", "c", "d", "b"])["optimum"][0], 0)

    def test_xor_different_choices_are_legal_in_different_loop_rounds(self):
        tree = node("loop", node("xor", leaf("a"), leaf("b")), leaf("repeat"))
        result = replay(tree, ["a", "repeat", "b"])
        self.assertEqual(result["optimum"][0], 0)
        matches = result["paths"][0]["matches"]
        self.assertEqual([match["loop_rounds"]["tree:0"] for match in matches], [1, 2, 2])
        self.assertNotEqual(matches[0]["scope"], matches[2]["scope"])
        self.assertGreater(replay(tree, ["a", "b"])["optimum"][0], 0)

    def test_global_context_disambiguates_duplicate_names(self):
        tree = node("xor", node("sequence", leaf("x"), leaf("a")), node("sequence", leaf("b"), leaf("x")))
        result = replay(tree, ["b", "x"])
        self.assertEqual(result["optimum"][0], 0)
        self.assertEqual([match["node_id"] for match in result["paths"][0]["matches"]],
                         ["tree:0.1.0", "tree:0.1.1"])

    def test_indistinguishable_branches_remain_multiple_candidates(self):
        result = replay(node("xor", leaf("x"), leaf("x")), ["x"])
        self.assertEqual(len(result["paths"]), 2)
        self.assertEqual({path["matches"][0]["node_id"] for path in result["paths"]},
                         {"tree:0.0", "tree:0.1"})
        self.assertFalse(result["alternatives_complete"])  # Enumeration is bounded, never a universal claim.

    def test_budget_failure_is_unknown(self):
        result = replay(node("sequence", leaf("a"), leaf("b")), ["a", "b"], EvidenceConfig(max_states=1))
        self.assertIsNone(result["optimum"])
        self.assertFalse(result["optimum_proven"])
        self.assertIn(result["limit_reason"], {"max_states", "frontier_budget"})

    def test_evidence_paths_store_only_deviations_not_full_markings(self):
        result = replay(node("sequence", leaf("a"), leaf("b")), ["a", "extra", "b"])
        moves = result["paths"][0]["moves"]
        self.assertTrue(all(move["kind"] in {"model", "log"} for move in moves))
        self.assertTrue(all("before" not in move and "after" not in move for move in moves))

    def test_unsupported_control_semantics_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            ExecutionNet(node("inclusive_or", leaf("a"), leaf("b")))

    def test_completed_loop_is_not_scope_of_following_event(self):
        tree = node("sequence", node("loop", leaf("a"), leaf("repeat")), leaf("end"))
        matches = replay(tree, ["a", "repeat", "a", "end"])["paths"][0]["matches"]
        self.assertEqual(matches[2]["loop_rounds"], {"tree:0.0": 2})
        self.assertEqual(matches[3]["loop_rounds"], {})

    def test_nested_loop_rounds_keep_outer_execution_context(self):
        tree = node("loop", node("loop", leaf("a"), leaf("inner")), leaf("outer"))
        matches = replay(tree, ["a", "inner", "a", "outer", "a"])["paths"][0]["matches"]
        self.assertEqual(matches[2]["loop_rounds"], {"tree:0": 1, "tree:0.0": 2})
        self.assertEqual(matches[4]["loop_rounds"], {"tree:0": 2, "tree:0.0": 1})

    def test_loop_language_matches_legacy_pm4py_without_playout(self):
        import torch
        from pm4py.objects.process_tree.obj import ProcessTree, Operator
        from pm4py.objects.conversion.process_tree import converter
        from pm4py.objects.petri_net import semantics

        def accepted(net, initial, final, names):
            places = list(net.places)

            def closure(markings):
                queue = list(markings)
                seen = {}
                while queue:
                    marking = queue.pop()
                    key = tuple(marking.get(place, 0) for place in places)
                    if key in seen:
                        continue
                    seen[key] = marking
                    for transition in semantics.enabled_transitions(net, marking):
                        if transition.label is None:
                            queue.append(semantics.execute(transition, net, marking))
                return list(seen.values())

            states = closure([initial])
            for name in names:
                states = closure([semantics.execute(transition, net, marking)
                    for marking in states for transition in semantics.enabled_transitions(net, marking)
                    if transition.label == name])
            return any(marking == final for marking in states)

        for labels in (("a",), ("a", "repeat"), ("a", "repeat", "alternate")):
            reference = ProcessTree(operator=Operator.LOOP)
            reference.children = [ProcessTree(label=name, parent=reference) for name in labels]
            net, initial, final = converter.apply(reference, variant=converter.Variants.TO_PETRI_NET)
            tree = node("loop", *(leaf(name) for name in labels))
            for size in range(4):
                for names in itertools.product(labels, repeat=size):
                    result = replay(tree, names, EvidenceConfig(ontology=False, max_alignments=1))
                    self.assertEqual(result["optimum"][0] == 0, accepted(net, initial, final, names), (labels, names))


class SemanticAndPipelineTests(unittest.TestCase):
    def test_curated_alias_changes_mapping_and_is_not_a_graph_only_feature(self):
        ontology = Ontology(dict(concepts=[dict(id="approve", label="approve request", aliases=["authorize request"], provenance="reviewed business glossary")]))
        tree = leaf("approve request")
        self.assertEqual(replay(tree, ["authorize request"], EvidenceConfig(), ontology)["optimum"][0], 0)
        self.assertGreater(replay(tree, ["authorize request"], EvidenceConfig(ontology=False), ontology)["optimum"][0], 0)

    def test_no_provenance_no_assertion(self):
        with self.assertRaises(ValueError):
            Ontology(dict(concepts=[dict(id="approve", label="approve")]))

    def test_trace_rule_does_not_apply_to_other_models(self):
        ontology = Ontology(dict(concepts=[dict(id=k, label=k, provenance="approved specification") for k in ("a", "b")],
            constraints=[dict(id="r", kind="requires_before", before="a", after="b", scope="trace", models=["model"], provenance="approved full-trace prerequisite")]))
        self.assertEqual(len(ontology.rule_evidence(["b"], "model")), 1)
        self.assertEqual(ontology.rule_evidence(["b"], "other"), [])

    def test_ambiguous_prior_concept_cannot_prove_missing_prerequisite(self):
        ontology = Ontology(dict(concepts=[
            dict(id="a", label="a", aliases=["unclear"], provenance="test glossary"),
            dict(id="other", label="other", aliases=["unclear"], provenance="test glossary"),
            dict(id="b", label="b", provenance="test glossary")],
            constraints=[dict(id="r", kind="requires_before", before="a", after="b", scope="trace",
                              models=["model"], provenance="test full-trace rule")]))
        self.assertEqual(ontology.rule_evidence(["unclear", "b"], "model")[0]["status"], "ambiguous")
        self.assertEqual(ontology.rule_evidence(["other", "b"], "model")[0]["status"], "violation")
        self.assertEqual(ontology.rule_evidence(["unclear", "a", "b"], "model"), [])

    def test_pipeline_ignores_gold_and_injection_metadata(self):
        config = EvidenceConfig()
        pipeline = EvidencePipeline(config, MemoryCatalog(node("sequence", leaf("receive request"), leaf("approve request"))))
        first = pipeline.prepare(record())
        changed = dict(record(), label="anomalous", cause="SECRET GOLD", raw_cause={"anomaly": "Insert"})
        second = pipeline.prepare(changed)
        for evidence in (first, second):
            evidence["alignment"].pop("elapsed_seconds")
        self.assertEqual(first, second)
        self.assertNotIn("SECRET GOLD", json.dumps(first))

    def test_no_model_and_group_mismatch_are_explicit(self):
        config = EvidenceConfig()
        self.assertEqual(EvidencePipeline(config).prepare(record())["availability"], "no_model")
        catalog = MemoryCatalog(leaf("a"))
        self.assertEqual(EvidencePipeline(config, catalog).prepare(dict(record(), group_id="other"))["availability"], "group_mismatch")

    def test_stale_converter_is_not_silently_reused(self):
        catalog = MemoryCatalog(leaf("a"))
        catalog.value["provenance"] = json.dumps(dict(compiler_code_hash="old"))
        evidence = EvidencePipeline(EvidenceConfig(), catalog).prepare(record())
        self.assertEqual(evidence["availability"], "stale_compiled_model")
        self.assertIsNone(evidence["alignment"])

    def test_ambiguous_comma_serialization_is_not_a_violation(self):
        catalog = MemoryCatalog(leaf("receive, inspect"))
        evidence = EvidencePipeline(EvidenceConfig(), catalog).prepare(record())
        self.assertEqual(evidence["availability"], "ambiguous_activity_delimiter")
        self.assertIsNone(evidence["alignment"])

    def test_conformance_abstentions_are_scored_without_dropping_rows(self):
        import importlib.util
        path = Path(__file__).resolve().parents[1]/"eval-process-evidence.py"
        spec = importlib.util.spec_from_file_location("eval_process_evidence", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        rows = []
        for label, best in [("normal", [0, 0]), ("anomalous", [1, 0]), ("anomalous", None), ("normal", None)]:
            rows.append(dict(label=label, process_evidence=dict(alignment=dict(optimum=best),
                availability="available" if best else "no_model", input_hash="input")))
        predictions, result = module.score(rows)
        self.assertEqual(len(predictions), 4)
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["scores"]["accuracy"], 0.5)
        self.assertEqual(result["scores"]["precision"], 1.0)
        self.assertEqual(result["scores"]["recall"], 0.5)

    def test_disabled_modules_do_not_read_catalog(self):
        class ExplodingCatalog:
            def get(self, *args):
                raise AssertionError("Disabled modules must not execute")
        value = EvidencePipeline(EvidenceConfig(ontology=False, graph=False), ExplodingCatalog()).prepare(record())
        self.assertEqual(value["availability"], "disabled")

    def test_graph_only_mapping_does_not_consult_ontology(self):
        class DisabledOntology(Ontology):
            def concept_ids(self, label):
                raise AssertionError("Graph-only mapping cannot consult semantic concepts")
        candidates, cut = DisabledOntology().candidates("a", [dict(id="one", label="a")], EvidenceConfig(ontology=False))
        self.assertEqual(candidates[0]["basis"], "exact")
        self.assertFalse(cut)

    def test_stale_evidence_is_rejected(self):
        config, ontology = EvidenceConfig(), Ontology()
        value = EvidencePipeline(config).prepare(record())
        with self.assertRaisesRegex(ValueError, "input mismatch"):
            validate_evidence(dict(record(), trace="[other]"), value, config, ontology)
        with self.assertRaisesRegex(ValueError, "config mismatch"):
            validate_evidence(record(), value, replace(config, graph=False), ontology)


class PromptTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = TextTokenizer()
        self.config = EvidenceConfig(max_evidence_tokens=4000)
        self.ontology = Ontology()
        self.row = record()
        self.row["process_evidence"] = EvidencePipeline(self.config).prepare(self.row)

    def test_baseline_tokens_and_prompt_are_preserved(self):
        config = EvidenceConfig(ontology=False, graph=False)
        expected = tokenize_checked(record(), self.tokenizer, 4096)
        actual = tokenize_evidence(record(), self.tokenizer, 4096, config, self.ontology)
        self.assertEqual(expected, {key: actual[key] for key in expected})
        messages, _ = budgeted_messages(record(), self.tokenizer, config, self.ontology, 4096)
        self.assertEqual(messages, base_messages(record()))

    def test_evaluation_prompt_does_not_depend_on_gold(self):
        first, _ = budgeted_messages(self.row, self.tokenizer, self.config, self.ontology, 4096)
        changed = dict(self.row, label="anomalous", cause="SECRET", raw_cause="SECRET")
        second, _ = budgeted_messages(changed, self.tokenizer, self.config, self.ontology, 4096)
        self.assertEqual(first, second)

    def test_budget_omits_evidence_preserves_whole_trace_and_answer(self):
        self.row.update(label="anomalous", cause="The request approval is missing.")
        base = tokenize_checked(self.row, self.tokenizer, 4096)
        tokens = tokenize_evidence(self.row, self.tokenizer, len(base["input_ids"]), self.config, self.ontology)
        self.assertTrue(tokens["evidence_omitted"])
        self.assertEqual(tokens["input_ids"], base["input_ids"])
        self.assertEqual(tokens["labels"], base["labels"])

    def test_complete_enhanced_prompt_mask(self):
        self.row.update(label="anomalous", cause="The request approval is missing.")
        messages, _ = budgeted_messages(self.row, self.tokenizer, self.config, self.ontology, 4096, training=True)
        prompt = self.tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
        tokens = tokenize_evidence(self.row, self.tokenizer, 4096, self.config, self.ontology)
        self.assertEqual(tokens["labels"][:len(prompt)], [-100]*len(prompt))
        self.assertTrue(all(value != -100 for value in tokens["labels"][len(prompt):]))

    def test_adapter_recipe_prevents_accidental_mixing(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "trace-only adapter"):
                check_adapter_recipe(temp, self.config, self.ontology)
            path = Path(temp)/"evidence_recipe.json"
            path.write_text(json.dumps(dict(config_hash=self.config.key, ontology_hash=self.ontology.key, prompt_hash=prompt_signature())), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "trained with evidence"):
                check_adapter_recipe(temp)
            self.assertIsNotNone(check_adapter_recipe(temp, self.config, self.ontology))

    def test_missing_activity_from_model_is_a_valid_explanation_reference(self):
        row = record()
        row["process_evidence"] = EvidencePipeline(EvidenceConfig(), MemoryCatalog(node("sequence", leaf("receive request"), leaf("verify identity"), leaf("approve request")))).prepare(row)
        result = check_output_references("Missing 'verify identity'.", "anomalous", row)
        self.assertEqual(result["unknown_quoted_activities"], [])
        self.assertFalse(result["full_semantic_consistency_verified"])


class SourceTests(unittest.TestCase):
    def test_targeted_index_keeps_source_hash_and_excludes_unreferenced_models(self):
        import csv
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bp, fb, sap = (root/name for name in ("bp", "fb", "sap"))
            for directory in (bp, fb, sap):
                directory.mkdir()
            payload = dict(resourceId="root", childShapes=[])
            (bp/"one.json").write_text(json.dumps(payload), encoding="utf-8")
            (fb/"one.bpmn").write_text("<xml/>", encoding="utf-8")
            with (sap/"one.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["Model ID", "Namespace", "Model JSON"])
                writer.writerow(["one", "http://b3mn.org/stencilset/bpmn2.0#", json.dumps(payload)])
                writer.writerow(["unused", "http://b3mn.org/stencilset/bpmn2.0#", "{}"])
            protocol = root/"protocol.jsonl"
            protocol.write_text("\n".join(json.dumps(dict(source_dataset=source, original_model_id=original, group_id=fingerprint(value)))
                for source, original, value in (("BPMAI", "one", payload), ("FBPM", "one.bpmn", "<xml/>"), ("SAP-SAM", "one", payload))), encoding="utf-8")
            catalog = Catalog(root/"catalog.sqlite")
            try:
                catalog.bind_protocol([protocol])
                index_sources(catalog, bp, fb, sap)
                index_sources(catalog, bp, fb, sap)
                self.assertIsNone(catalog.get("SAP-SAM", "unused"))
                self.assertTrue(all(row["status"] == "matched" for row in catalog.report()["models"]))
                with self.assertRaisesRegex(ValueError, "new catalog"):
                    (sap/"one.csv").write_text("changed", encoding="utf-8")
                    index_sources(catalog, bp, fb, sap)
            finally:
                catalog.close()

    def test_legacy_cleaned_conversion_and_raw_node_provenance(self):
        specs = [("start", "StartNoneEvent", ""), ("receive", "Task", "ReceiveRequest"),
                 ("approve", "Task", "ApproveRequest"), ("end", "EndNoneEvent", "")]
        payload = dict(resourceId="root", childShapes=[dict(resourceId=key, stencil=dict(id=kind),
            properties=dict(name=name), outgoing=[dict(resourceId=specs[i+1][0])] if i+1<len(specs) else [])
            for i, (key, kind, name) in enumerate(specs)])
        result = compile_model(dict(source="BPMAI", payload=json.dumps(payload), raw_hash=fingerprint(payload)))
        self.assertEqual(replay(result["tree"], ["receive request", "approve request"])["optimum"][0], 0)
        raw_ids = {item for value in result["provenance"]["raw_node_candidates"].values() for item in value}
        self.assertEqual(raw_ids, {"receive", "approve"})


if __name__ == "__main__":
    unittest.main()

"""BDE-OP mechanisms on temporary synthetic records; no weights, GPU or downloads."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from bde_op.artifacts import prepare_file, validate_file
from bde_op.comparator import predict, score
from bde_op.config import BdeOpConfig
from bde_op.knowledge import Knowledge, model_scope
from bde_op.pipeline import BdeOpPipeline, validate_evidence
from bde_op.qwen import (artifact_recipe, budgeted_messages, check_adapter_recipe,
                       format_evidence_generation, prompt_signature, tokenize_evidence)
from bde_op.runtime import load_backend
from bde_op.semantics import LocalOntology
from process_evidence.config import fingerprint
from process_evidence.sources import Catalog, compiler_signature
from qwen_evidence import base_messages


def task(key, label, documentation=""):
    return dict(resourceId=key, stencil=dict(id="Task"),
                properties=dict(name=label, documentation=documentation), childShapes=[], outgoing=[])


def model():
    payload = dict(resourceId="root", stencil=dict(id="BPMNDiagram"), properties={}, childShapes=[
        dict(resourceId="pool", stencil=dict(id="Pool"), properties=dict(name="Company"), childShapes=[
            dict(resourceId="lane", stencil=dict(id="Lane"), properties=dict(name="Review team"), childShapes=[
                task("receive", "receive request", "Record the submitted request."),
                task("approve", "approve request", "Review the request before approval.")], outgoing=[])], outgoing=[])])
    return dict(source="BPMAI", original_id="one", raw_hash=fingerprint(payload), payload=json.dumps(payload),
                status="matched", compile_status="ok", tree=json.dumps(dict(operator="sequence", children=[
                    dict(label="receive request"), dict(label="approve request")])),
                provenance=json.dumps(dict(compiler_code_hash=compiler_signature(),
                    raw_node_candidates={"tree:0.0": ["receive"], "tree:0.1": ["approve"]})))


def record():
    return dict(source_dataset="BPMAI", original_model_id="one", model_id="model", group_id=model()["raw_hash"],
                trace="[receive request,approve request]", label="normal", cause="", raw_cause="")


class MemoryCatalog:
    def __init__(self, value=None):
        self.value = value or model()

    def get(self, *args):
        return self.value


class TextTokenizer:
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        text = "".join("<"+v["role"]+">"+v["content"] for v in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return [ord(v) for v in text] if tokenize else text


def proof(kind="training_review", approved=True):
    return dict(kind=kind, review_status="approved" if approved else "unreviewed",
                source="Synthetic specification", locator="section 1", reviewed_by="test reviewer")


def knowledge(with_rule=True):
    scope = model_scope(record())
    return Knowledge(dict(version=1, protocol="D1", concepts=[
        dict(id="receive", label="receive request", aliases=[], models=[scope], provenance=proof()),
        dict(id="approve", label="approve request", aliases=["authorize request"], models=[scope], provenance=proof())],
        constraints=[dict(id="rule", kind="requires_before", before="receive", after="approve", scope="trace",
                          models=[scope], provenance=proof())] if with_rule else []))


class BdeOpMechanismTests(unittest.TestCase):
    def test_instance_ids_isolate_equal_names_and_revisions(self):
        first = LocalOntology(model(), record())
        value, row = model(), record()
        value["original_id"] = row["original_model_id"] = "two"
        other = LocalOntology(value, row)
        self.assertNotEqual(first.instance_id("approve"), other.instance_id("approve"))
        document = first.document([dict(id="n", label="approve request")], {"n": ["approve"]})
        self.assertTrue(document["facts"])
        self.assertTrue(all(v["subject_type"] == "Activity" and v["model_scope"] == model_scope(record()) for v in document["facts"]))
        self.assertFalse(document["inferred_business_rules"])
        self.assertEqual(document["entities"][first.instance_id("approve")]["type"], "Activity")
        self.assertIn(first.instance_id("approve", "Documentation"), document["entities"])

    def test_reject_unreviewed_or_unscoped_knowledge(self):
        for change in (dict(models=[]), dict(provenance=proof(approved=False)), dict(provenance="a guess")):
            doc = deepcopy(knowledge().document)
            doc["concepts"][0].update(change)
            with self.assertRaises(ValueError):
                Knowledge(doc)

    def test_training_boundary_and_protocol_are_explicit(self):
        curated = knowledge()
        curated.validate_training_boundary([model_scope(record())])
        with self.assertRaisesRegex(ValueError, "training boundary"):
            curated.validate_training_boundary([])
        doc = deepcopy(curated.document)
        doc["protocol"] = "test"
        with self.assertRaises(ValueError):
            Knowledge(doc)

    def test_alias_affects_global_alignment_only_in_its_revision(self):
        row = dict(record(), trace="[receive request,authorize request]")
        config = BdeOpConfig(model_context=False)
        ev = BdeOpPipeline(config, MemoryCatalog(), knowledge()).prepare(row)
        self.assertEqual(ev["mapping"][1][0]["basis"], "ontology_alias")
        self.assertTrue(ev["mapping"][1][0]["provenance"])
        self.assertEqual(ev["alignment"]["optimum"][0], 0)
        value = model()
        value["raw_hash"] = "new-revision"
        changed = dict(row, group_id="new-revision")
        other = BdeOpPipeline(config, MemoryCatalog(value), knowledge()).prepare(changed)
        self.assertFalse(other["mapping"][1])
        self.assertGreater(other["alignment"]["optimum"][0], 0)

    def test_disable_aliases_and_rules_independently(self):
        row = dict(record(), trace="[authorize request]")
        evidence = BdeOpPipeline(BdeOpConfig(reviewed_aliases=False, local_rules=False), MemoryCatalog(), knowledge()).prepare(row)
        self.assertFalse(evidence["mapping"][0])
        self.assertFalse(any(v["kind"] == "semantic_prerequisite" for v in evidence["items"]))

    def test_rules_report_support_violation_and_ambiguity(self):
        config = BdeOpConfig()
        bound = knowledge().bind(record(), config)
        for names, status in ((["receive request", "approve request"], "support"), (["approve request"], "violation")):
            self.assertEqual(bound.rule_evidence(names, "model")[0]["status"], status)
        doc = deepcopy(knowledge().document)
        doc["concepts"].append(dict(id="other", label="other", aliases=["receive request"],
                                    models=[model_scope(record())], provenance=proof()))
        bound = Knowledge(doc).bind(record(), config)
        self.assertEqual(bound.rule_evidence(["receive request", "approve request"], "model")[0]["status"], "ambiguous")

    def test_unsupported_iteration_rule_is_rejected(self):
        doc = deepcopy(knowledge().document)
        doc["constraints"][0]["scope"] = "loop_round"
        with self.assertRaises(ValueError):
            Knowledge(doc)

    def test_gold_never_changes_semantic_or_graph_evidence(self):
        pipeline = BdeOpPipeline(BdeOpConfig(graph=False), MemoryCatalog(), knowledge())
        first = pipeline.prepare(record())
        second = pipeline.prepare(dict(record(), label="anomalous", cause="PRIVATE ANSWER", raw_cause="INJECTION"))
        self.assertEqual(first, second)
        self.assertNotIn("PRIVATE ANSWER", json.dumps(second))

    def test_joint_evidence_contains_typed_facts_and_structure(self):
        evidence = BdeOpPipeline(BdeOpConfig(), MemoryCatalog(), knowledge()).prepare(record())
        self.assertEqual(evidence["alignment"]["optimum"][0], 0)
        facts = [fact for v in evidence["items"] if v["kind"] == "model_semantics" for fact in v["facts"]]
        self.assertTrue(facts)
        self.assertTrue(all(v["model_scope"]["raw_hash"] == record()["group_id"] for v in facts))

    def test_selected_mapping_and_fact_scopes_are_validated(self):
        config, curated, row = BdeOpConfig(), knowledge(), record()
        evidence = BdeOpPipeline(config, MemoryCatalog(), curated).prepare(row)
        validate_evidence(row, evidence, config, curated)
        altered = deepcopy(evidence)
        altered["alignment"]["paths"][0]["matches"][0]["node_id"] = "foreign-node"
        with self.assertRaises(ValueError):
            validate_evidence(row, altered, config, curated)
        altered = deepcopy(evidence)
        next(v for v in altered["items"] if v["kind"] == "model_semantics")["facts"][0]["model_scope"] = {}
        with self.assertRaises(ValueError):
            validate_evidence(row, altered, config, curated)

    def test_graph_only_does_not_parse_semantic_metadata(self):
        with patch("process_evidence.pipeline.ModelOntology", side_effect=AssertionError("disabled parser")), \
             patch("bde_op.pipeline.LocalOntology", side_effect=AssertionError("disabled local parser")):
            evidence = BdeOpPipeline(BdeOpConfig(ontology=False, model_context=False), MemoryCatalog()).prepare(record())
        self.assertFalse(any(v["kind"] in {"semantic_mapping", "semantic_prerequisite", "model_semantics"} for v in evidence["items"]))

    def test_ontology_only_avoids_execution_search(self):
        with patch("process_evidence.pipeline.align", side_effect=AssertionError("disabled graph")):
            evidence = BdeOpPipeline(BdeOpConfig(graph=False), MemoryCatalog()).prepare(record())
        self.assertIsNone(evidence["alignment"])
        self.assertTrue(any(v["kind"] == "model_semantics" for v in evidence["items"]))

    def test_prompt_gold_blind_complete_and_response_masked(self):
        config, curated, tokenizer = BdeOpConfig(max_evidence_tokens=10000), knowledge(), TextTokenizer()
        row = record()
        row["process_evidence"] = json.dumps(BdeOpPipeline(config, MemoryCatalog(), curated).prepare(row))
        text, _ = format_evidence_generation(row, tokenizer, 20000, 128, config, curated)
        changed = dict(row, label="anomalous", cause="PRIVATE ANSWER", raw_cause="INJECTION")
        self.assertEqual(text, format_evidence_generation(changed, tokenizer, 20000, 128, config, curated)[0])
        self.assertIn(row["trace"], text)
        self.assertIn("model_semantics", text)
        self.assertIn("alignment_summary", text)
        tokens = tokenize_evidence(row, tokenizer, 20000, config, curated)
        self.assertTrue(any(v == -100 for v in tokens["labels"]))
        self.assertTrue(any(v != -100 for v in tokens["labels"]))

    def test_budget_preserves_full_trace_and_answer(self):
        config, curated, tokenizer = BdeOpConfig(), knowledge(), TextTokenizer()
        row = dict(record(), label="anomalous", cause="The activity 'approve request' is missing.")
        row["process_evidence"] = json.dumps(BdeOpPipeline(config, MemoryCatalog(), curated).prepare(row))
        base = base_messages(row, training=True)
        limit = len(tokenizer.apply_chat_template(base))
        messages, meta = budgeted_messages(row, tokenizer, config, curated, limit, training=True)
        self.assertEqual(messages, base)
        self.assertTrue(meta["omitted_for_budget"])

    def test_old_and_new_backends_are_explicit(self):
        root = Path(__file__).resolve().parents[1]
        old, old_backend = load_backend(root/"configs/evidence/joint.json")
        new, new_backend = load_backend(root/"configs/bde_op/joint.json")
        self.assertEqual(old_backend.__name__, "qwen_evidence")
        self.assertEqual(new_backend.__name__, "bde_op.qwen")
        self.assertNotEqual(old.key, new.key)

    def test_same_evidence_comparator_retains_unknown_cases(self):
        config = BdeOpConfig()
        rows = []
        for row in (record(), dict(record(), trace="[receive request]", label="anomalous")):
            rows.append(dict(row, process_evidence=json.dumps(BdeOpPipeline(config, MemoryCatalog()).prepare(row))))
        unknown = deepcopy(rows[0])
        evidence = json.loads(unknown["process_evidence"])
        evidence["alignment"]["optimum"] = None
        unknown["process_evidence"] = json.dumps(evidence)
        _, metrics = score(rows+[unknown])
        self.assertEqual(metrics["scores"]["accuracy"], 2/3)
        self.assertEqual(metrics["coverage"], 2/3)
        truncated = json.loads(rows[0]["process_evidence"])
        truncated["candidate_list_truncated"] = True
        self.assertEqual(predict(truncated)["predicted_label"], "")


class BdeOpArtifactTests(unittest.TestCase):
    def fixture(self, root):
        protocol = root/"protocol"
        protocol.mkdir()
        rows = [record(), dict(record(), trace="[receive request]", label="anomalous", cause="Missing approval.")]
        source = protocol/"train_D1.jsonl"
        source.write_text("".join(json.dumps(v)+"\n" for v in rows), encoding="utf-8")
        catalog_path = root/"catalog.sqlite"
        catalog = Catalog(catalog_path)
        value = model()
        keys = list(value)
        catalog.db.execute("INSERT INTO models("+",".join(keys)+") VALUES("+",".join("?" for _ in keys)+")", tuple(value.values()))
        catalog.db.commit()
        catalog.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        catalog.close()
        return protocol, source, catalog_path, rows

    def test_new_cli_arrow_and_local_qwen_tokenizer_integration(self):
        project = Path(__file__).resolve().parents[1]
        tokenizer_path = Path(os.environ.get("BDE_OP_BASE_TOKENIZER", project/"Qwen2.5-3B"))
        if not tokenizer_path.is_dir():
            self.skipTest("Local tokenizer not present")
        import torch  # Initialize Windows native runtime before Arrow DLLs.
        import datasets
        from qwen_common import load_tokenizer
        tokenizer = load_tokenizer(str(tokenizer_path.resolve()))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            protocol, source, catalog, _ = self.fixture(root)
            output = root/"enhanced"/"train_D1.jsonl"
            ontology = root/"knowledge.json"
            curated = knowledge()
            ontology.write_text(json.dumps(curated.document), encoding="utf-8")
            for stage in ("augment", "validate"):
                result = subprocess.run([sys.executable, "-B", str(project/"prepare-bde-op.py"), stage,
                    "--protocol_dir", str(protocol), "--input", str(source), "--output", str(output),
                    "--catalog", str(catalog), "--config", str(project/"configs/bde_op/joint.json"),
                    "--ontology", str(ontology)], cwd=project, capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            config = BdeOpConfig.load(project/"configs/bde_op/joint.json")
            data = datasets.load_dataset("json", data_files=str(output), split="train", cache_dir=str(root/"ds"))
            self.assertEqual(len(data), 2)
            for row in data:
                encoded = tokenize_evidence(row, tokenizer, 2048, config, curated)
                self.assertLessEqual(len(encoded["input_ids"]), 2048)
                self.assertGreater(encoded["shown_alignment_summary_items"], 0)
                self.assertGreater(encoded["shown_model_semantics_items"], 0)
                supervised = [v for v in encoded["labels"] if v != -100]
                self.assertIn(row["label"], tokenizer.decode(supervised))
                prompt, meta = format_evidence_generation(row, tokenizer, 2048, 128, config, curated)
                self.assertIn(row["trace"], prompt)
                self.assertLessEqual(meta["evidence_tokens"], config.max_evidence_tokens)
                self.assertLessEqual(meta["input_tokens"]+128, 2048)
                changed = dict(row, cause="PRIVATE ANSWER", raw_cause="PRIVATE INJECTION", label="anomalous")
                self.assertEqual(prompt, format_evidence_generation(changed, tokenizer, 2048, 128, config, curated)[0])

    def test_preservation_recipe_resume_and_adapter_isolation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            protocol, source, catalog, rows = self.fixture(root)
            output = root/"enhanced"/"train_D1.jsonl"
            config, curated = BdeOpConfig(), knowledge()
            original = source.read_bytes()
            prepare_file(source, output, config, curated, catalog, protocol)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(validate_file(source, output, config, curated)["rows"], 2)
            enriched = [json.loads(v) for v in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([{k: v for k, v in row.items() if k != "process_evidence"} for row in enriched], rows)
            recipe = artifact_recipe(output, config, curated)
            adapter = root/"adapter"
            adapter.mkdir()
            (adapter/"evidence_recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
            self.assertEqual(check_adapter_recipe(adapter, config, curated)["prompt_hash"], prompt_signature())
            with self.assertRaises(ValueError):
                check_adapter_recipe(adapter, BdeOpConfig(graph=False), curated)
            with self.assertRaises(FileExistsError):
                prepare_file(source, output, config, curated, catalog, protocol)
            with self.assertRaises(ValueError):
                prepare_file(source, protocol/"bad.jsonl", config, curated, catalog, protocol)
            with self.assertRaises(ValueError):
                prepare_file(source, root/"wrong.jsonl", config, Knowledge(dict(version=1, protocol="D2", concepts=[], constraints=[])), catalog, protocol)

    def test_torn_partial_resumes_and_changed_gold_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            protocol, source, catalog, rows = self.fixture(root)
            output = root/"enhanced"/"train_D1.jsonl"
            config, curated = BdeOpConfig(), knowledge()
            original_prepare = BdeOpPipeline.prepare
            calls = []
            def interrupted(pipeline, row):
                calls.append(row)
                if len(calls) == 2:
                    raise RuntimeError("test interruption")
                return original_prepare(pipeline, row)
            with patch.object(BdeOpPipeline, "prepare", interrupted):
                with self.assertRaises(RuntimeError):
                    prepare_file(source, output, config, curated, catalog, protocol)
            partial = Path(str(output)+".partial")
            saved = partial.read_bytes()
            altered = json.loads(saved.decode("utf-8"))
            altered["label"] = "anomalous"
            partial.write_text(json.dumps(altered)+"\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare_file(source, output, config, curated, catalog, protocol, resume=True)
            partial.write_bytes(saved+b'{"torn":')
            prepare_file(source, output, config, curated, catalog, protocol, resume=True)
            self.assertEqual(validate_file(source, output, config, curated)["rows"], 2)


if __name__ == "__main__":
    unittest.main()

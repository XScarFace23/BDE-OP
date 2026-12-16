"""Immutable protocol preparation; reviewed knowledge is bounded by train provenance."""
from collections import Counter
import json
import os
from pathlib import Path
import sqlite3
import time

from process_evidence.config import fingerprint
from process_evidence.pipeline import identity
from process_evidence.sources import Catalog, file_hash, read_jsonl

from . import VERSION
from .knowledge import model_scope
from .pipeline import BdeOpPipeline, validate_evidence

FILES = ("train_D1", "train_D2", "test_D1", "test_D2", "test_D1_cause", "test_D2_cause")


def write_json(path, value):
    path = Path(path)
    partial = Path(str(path)+".writing")
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(partial, path)


def protect_output(target, protocol_dir):
    target, protocol_dir = Path(target).resolve(), Path(protocol_dir).resolve()
    if target == protocol_dir or protocol_dir in target.parents:
        raise ValueError("Outputs must stay outside the immutable protocol directory")


def boundary(ontology, protocol_dir):
    path = Path(protocol_dir)/f"train_{ontology.protocol}.jsonl"
    scopes = {tuple(model_scope(row).values()) for row in read_jsonl(path)}
    ontology.validate_training_boundary([dict(zip(("source_dataset", "original_model_id", "raw_hash"), v)) for v in scopes])
    return dict(protocol=ontology.protocol, train_source=str(path.resolve()), train_sha256=file_hash(path),
                train_model_revisions=len(scopes))


def semantic_content(evidence):
    result = dict(evidence)
    if result.get("alignment"):
        result["alignment"] = {k: v for k, v in result["alignment"].items() if k != "elapsed_seconds"}
    return result


def prepare_file(source, output, config, ontology, catalog_path, protocol_dir, resume=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    protocol_dir, catalog_path = Path(protocol_dir).resolve(), Path(catalog_path).resolve()
    protect_output(output, protocol_dir)
    if source.parent != protocol_dir or source.stem not in FILES or source.suffix != ".jsonl":
        raise ValueError("Input must be one of the six fixed protocol JSONL files")
    protocol = source.stem.split("_")[1]
    if protocol != ontology.protocol:
        raise ValueError("Use the corresponding knowledge_D1 or knowledge_D2 document")
    if output.exists() or Path(str(output)+".manifest.json").exists():
        raise FileExistsError("Use a new output; completed evidence artifacts are never overwritten")
    wal = Path(str(catalog_path)+"-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("Catalog has active WAL transactions; finish catalog preparation before using its frozen snapshot")
    training = boundary(ontology, protocol_dir)
    recipe = dict(method="bde_op_v1", version=VERSION, protocol=protocol, source=str(source),
        source_sha256=file_hash(source), output=str(output), config_hash=config.key,
        ontology_hash=ontology.key if config.ontology else None, catalog_sha256=file_hash(catalog_path),
        training_boundary=training)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial, receipt = Path(str(output)+".partial"), Path(str(output)+".partial.recipe.json")
    if resume:
        if not partial.exists() or not receipt.exists() or json.loads(receipt.read_text(encoding="utf-8")) != recipe:
            raise ValueError("Resume requires the identical source/configuration/knowledge/catalog receipt")
    elif partial.exists() or receipt.exists():
        raise FileExistsError("Partial evidence exists; use --resume or a new output")
    lock = Path(str(output)+".lock")
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    catalog = cache = None
    counts, started = Counter(), time.monotonic()
    try:
        if not resume:
            write_json(receipt, recipe)
        catalog = Catalog(catalog_path, readonly=True)
        pipeline = BdeOpPipeline(config, catalog, ontology)
        cache = sqlite3.connect(str(output)+".cache.sqlite")
        cache.execute("CREATE TABLE IF NOT EXISTS evidence(key TEXT PRIMARY KEY,value TEXT)")
        cache_prefix = [VERSION, config.key, recipe["ontology_hash"], recipe["catalog_sha256"], ontology.protocol]

        def prepare(record):
            key = fingerprint([cache_prefix, identity(record)])
            saved = cache.execute("SELECT value FROM evidence WHERE key=?", (key,)).fetchone()
            if saved:
                return json.loads(saved[0])
            evidence = pipeline.prepare(identity(record))
            if evidence["availability"] in {"model_pending", "stale_compiled_model", "no_model", "group_mismatch", "missing", "group_mismatch", "conflicting_source"}:
                raise ValueError(f"Unprepared/mismatched source BPMN: {evidence['availability']}; no formal artifact published")
            cache.execute("INSERT INTO evidence VALUES(?,?)", (key, json.dumps(evidence, ensure_ascii=False)))
            return evidence

        def account(evidence):
            counts["rows"] += 1
            counts["availability:"+evidence["availability"]] += 1
            for kind in ("model_semantics", "semantic_mapping", "semantic_prerequisite", "alignment_summary"):
                counts["rows_with_"+kind] += any(v["kind"] == kind for v in evidence["items"])

        originals = iter(read_jsonl(source))
        if resume:
            # Only an unfinished last line is removed; every complete row is verified.
            with partial.open("r+b") as stream:
                stream.seek(0, os.SEEK_END)
                position = stream.tell()-1
                if position >= 0:
                    stream.seek(position)
                    if stream.read(1) != b"\n":
                        while position >= 0:
                            stream.seek(position)
                            if stream.read(1) == b"\n":
                                break
                            position -= 1
                        stream.truncate(position+1)
            for saved in read_jsonl(partial):
                original = next(originals, None)
                if original is None or {k: v for k, v in saved.items() if k != "process_evidence"} != original:
                    raise ValueError("Partial artifact differs from the immutable protocol")
                evidence = json.loads(saved["process_evidence"])
                if semantic_content(evidence) != semantic_content(prepare(original)):
                    raise ValueError("Partial evidence semantics changed; use a new output")
                validate_evidence(original, evidence, config, ontology)
                account(evidence)
        with partial.open("a" if resume else "x", encoding="utf-8", newline="\n") as stream:
            for original in originals:
                if "process_evidence" in original:
                    raise ValueError("Use original protocol records, not already enhanced data")
                evidence = prepare(original)
                validate_evidence(original, evidence, config, ontology)
                stream.write(json.dumps(dict(original, process_evidence=json.dumps(evidence, ensure_ascii=False)), ensure_ascii=False)+"\n")
                account(evidence)
                if counts["rows"] % 100 == 0:
                    cache.commit()
                    print(f"BDE-OP prepared {counts['rows']:,} unchanged records", flush=True)
        cache.commit()
        if file_hash(source) != recipe["source_sha256"] or file_hash(catalog_path) != recipe["catalog_sha256"]:
            raise ValueError("Protocol/catalog changed during preparation")
        if file_hash(training["train_source"]) != training["train_sha256"]:
            raise ValueError("Training boundary changed during preparation")
        manifest = dict(recipe, config=config.as_dict(), counts=dict(counts), output_sha256=file_hash(partial),
            source_role="train" if source.stem.startswith("train_") else "test", records_preserved=True,
            gold_fields_used_for_evidence=False, ready_for_training=True,
            elapsed_seconds=time.monotonic()-started, curated_concepts=len(ontology.concepts),
            curated_constraints=len(ontology.constraints), inference_requires_corresponding_bpmn=True)
        os.replace(partial, output)
        write_json(str(output)+".manifest.json", manifest)
        receipt.unlink()
        return manifest
    finally:
        if cache is not None:
            cache.close()
        if catalog is not None:
            catalog.close()
        lock.unlink(missing_ok=True)


def validate_file(source, enhanced, config, ontology):
    from .qwen import artifact_recipe
    artifact_recipe(enhanced, config, ontology)
    count = 0
    from itertools import zip_longest
    for original, row in zip_longest(read_jsonl(source), read_jsonl(enhanced)):
        if original is None or row is None or {k: v for k, v in row.items() if k != "process_evidence"} != original:
            raise ValueError("Original fields, record order or count changed")
        evidence = json.loads(row["process_evidence"])
        validate_evidence(original, evidence, config, ontology)
        count += 1
    manifest = json.loads(Path(str(enhanced)+".manifest.json").read_text(encoding="utf-8"))
    if file_hash(source) != manifest["source_sha256"]:
        raise ValueError("Validation source is not the protocol bound to this artifact")
    if count != manifest["counts"]["rows"]:
        raise ValueError("Evidence count differs from manifest")
    return dict(rows=count, original_records_unchanged=True, method="bde_op_v1")

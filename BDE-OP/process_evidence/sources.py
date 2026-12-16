"""Targeted, resumable raw-model catalog. Never regenerate protocol records."""
from collections import Counter
import csv
import json
from pathlib import Path
import sqlite3

from .config import fingerprint

BPMN_NAMESPACE = "http://b3mn.org/stencilset/bpmn2.0#"


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"Blank JSONL record: {path}:{number}")
            yield json.loads(line)


def file_hash(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compiler_signature():
    root = Path(__file__).resolve().parents[1]
    code_files = ["process_evidence/tree_cleanup.py", "conversion/jsontopetrinetconverter.py",
                  "conversion/bpmnjsonanalyzer.py", "labelparser/label_utils.py",
                  "process_evidence/sources.py", "process_evidence/execution.py"]
    return fingerprint({name: file_hash(root/name) for name in code_files})


class Catalog:
    def __init__(self, path, readonly=False):
        path = Path(path).resolve()
        if readonly:
            self.db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(path)
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.executescript('''
                CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT);
                CREATE TABLE IF NOT EXISTS shards(path TEXT PRIMARY KEY,size INTEGER,mtime INTEGER);
                CREATE TABLE IF NOT EXISTS models(
                    source TEXT, original_id TEXT, expected_group TEXT,
                    raw_hash TEXT, payload TEXT, origin TEXT, status TEXT DEFAULT 'missing',
                    tree TEXT, provenance TEXT, compile_status TEXT DEFAULT 'pending', error TEXT,
                    PRIMARY KEY(source,original_id));
            ''')
        self.db.row_factory = sqlite3.Row

    def close(self):
        self.db.close()

    def bind_protocol(self, files):
        files = sorted(Path(path).resolve() for path in files)
        receipts = {str(path): file_hash(path) for path in files}
        key = fingerprint(receipts)
        previous = self.db.execute("SELECT value FROM metadata WHERE key='protocol'").fetchone()
        if previous and previous[0] != key:
            raise ValueError("Protocol changed. Use a new catalog; existing splits must remain fixed.")
        self.db.execute("INSERT OR REPLACE INTO metadata VALUES('protocol',?)", (key,))
        self.db.execute("INSERT OR REPLACE INTO metadata VALUES('protocol_files',?)", (json.dumps(receipts),))
        for path in files:
            for row in read_jsonl(path):
                source, original = row["source_dataset"], str(row["original_model_id"])
                expected = row.get("group_id")
                old = self.db.execute("SELECT expected_group FROM models WHERE source=? AND original_id=?",
                                      (source, original)).fetchone()
                if old and old[0] != expected:
                    raise ValueError("Conflicting source-group references in fixed protocol")
                self.db.execute("INSERT OR IGNORE INTO models(source,original_id,expected_group) VALUES(?,?,?)",
                                (source, original, expected))
        self.db.commit()

    def put(self, source, original_id, payload, origin):
        old = self.db.execute("SELECT * FROM models WHERE source=? AND original_id=?",
                              (source, str(original_id))).fetchone()
        if old is None:
            return
        raw_hash = fingerprint(payload)
        if old["raw_hash"] and old["raw_hash"] != raw_hash:
            self.db.execute("UPDATE models SET status='conflicting_source',compile_status='blocked',error=? WHERE source=? AND original_id=?",
                            ("Duplicate source ID has different contents", source, str(original_id)))
            return
        if old["status"] == "conflicting_source":
            return
        status = "matched" if not old["expected_group"] or raw_hash == old["expected_group"] else "group_mismatch"
        self.db.execute("UPDATE models SET raw_hash=?,payload=?,origin=?,status=? WHERE source=? AND original_id=?",
                        (raw_hash, json.dumps(payload, ensure_ascii=False), origin, status, source, str(original_id)))

    def get(self, source, original_id):
        row = self.db.execute("SELECT * FROM models WHERE source=? AND original_id=?",
                              (source, str(original_id))).fetchone()
        return dict(row) if row else None

    def report(self):
        return dict(models=[dict(row) for row in self.db.execute(
            "SELECT source,status,compile_status,COUNT(*) AS count FROM models GROUP BY source,status,compile_status ORDER BY source,status,compile_status")],
            indexed_shards=self.db.execute("SELECT COUNT(*) FROM shards").fetchone()[0])


def index_sources(catalog, bpmai, fbpm, sap):
    """Scan SAP CSVs once, storing only models referenced by the fixed protocol."""
    csv.field_size_limit(128 * 1024 * 1024)
    bpmai, fbpm, sap = Path(bpmai).resolve(), Path(fbpm).resolve(), Path(sap).resolve()
    for directory in (bpmai, fbpm, sap):
        if not directory.is_dir():
            raise FileNotFoundError(directory)
    tasks = [("BPMAI", path) for path in sorted(bpmai.glob("*.json")) if not path.name.endswith(".meta.json")]
    tasks += [("FBPM", path) for path in sorted(fbpm.rglob("*.bpmn"))]
    tasks += [("SAP-SAM", path) for path in sorted(sap.glob("*.csv"))]
    wanted = {(row[0], row[1]) for row in catalog.db.execute("SELECT source,original_id FROM models")}
    if any(not any(s == source for s, _ in tasks) for source in {s for s, _ in wanted}):
        raise ValueError("A referenced source has no input files")
    counts = Counter()
    for source, path in tasks:
        stat = path.stat()
        previous = catalog.db.execute("SELECT size,mtime FROM shards WHERE path=?", (str(path),)).fetchone()
        if previous:
            if tuple(previous) != (stat.st_size, stat.st_mtime_ns):
                raise ValueError(f"Source changed: {path}. Use a new catalog.")
            continue
        original = path.relative_to(fbpm).as_posix() if source == "FBPM" else path.stem
        # Avoid opening thousands of unrelated BPMAI/FBPM files.
        if source != "SAP-SAM" and (source, original) not in wanted:
            continue
        try:
            if source == "BPMAI":
                catalog.put(source, original, json.loads(path.read_text(encoding="utf-8")), str(path))
            elif source == "FBPM":
                catalog.put(source, original, path.read_text(encoding="utf-8-sig"), str(path))
            else:
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    reader = csv.DictReader(stream)
                    headers = {name.replace(" ", "_").lower(): name for name in reader.fieldnames or []}
                    if not {"model_id", "namespace", "model_json"} <= headers.keys():
                        raise ValueError(f"Unexpected SAP CSV header: {path}")
                    for number, row in enumerate(reader, 2):
                        original = row[headers["model_id"]]
                        if (source, original) not in wanted:
                            continue
                        if row[headers["namespace"]] != BPMN_NAMESPACE:
                            continue
                        catalog.put(source, original, json.loads(row[headers["model_json"]]), f"{path}:{number}")
            catalog.db.execute("INSERT INTO shards VALUES(?,?,?)", (str(path), stat.st_size, stat.st_mtime_ns))
            catalog.db.commit()
        except Exception:
            catalog.db.rollback()
            raise
        counts[source] += 1
        if source == "SAP-SAM":
            print(f"Indexed {path.name}; SAP shards completed this run: {counts[source]}", flush=True)
    return catalog.report()


def compile_model(task):
    """Reproduce the legacy pre-playout representation without doing playout.

    Called in an isolated CPU worker, with a hard timeout enforced by the caller.
    Raw node IDs lost by the legacy converter remain candidate provenance only.
    """
    import pm4py
    from pm4py.objects.process_tree.obj import Operator
    from conversion.jsontopetrinetconverter import JsonToPetriNetConverter
    from .tree_cleanup import cleanse_tree
    import tempfile
    import xml.etree.ElementTree as ET

    payload = json.loads(task["payload"])
    raw_nodes = []
    if task["source"] == "FBPM":
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.bpmn"
            path.write_text(payload, encoding="utf-8")
            bpmn = pm4py.read_bpmn(str(path))
            net, im, fm = pm4py.convert_to_petri_net(bpmn)
        for node in ET.fromstring(payload).iter():
            if node.get("id") and node.get("name"):
                raw_nodes.append(dict(id=node.get("id"), label=" ".join(node.get("name").split())))
    else:
        from labelparser.label_utils import sanitize_label
        stack = list(payload.get("childShapes", []))
        while stack:
            node = stack.pop()
            stack.extend(node.get("childShapes", []))
            label = node.get("properties", {}).get("name", "")
            if label:
                kind = node.get("stencil", {}).get("id", "")
                normalized = sanitize_label(label) if kind == "Task" else f"{kind} ({label})"
                if kind == "CollapsedSubprocess":
                    normalized = normalized[21:-1]
                raw_nodes.append(dict(id=node["resourceId"], label=" ".join(normalized.split())))
        net, im, fm = JsonToPetriNetConverter().convert_to_petri_net(json.dumps(payload), False)
    tree = pm4py.convert_to_process_tree(net, im, fm)
    cleanse_tree(tree)
    names = {Operator.SEQUENCE: "sequence", Operator.XOR: "xor",
             Operator.PARALLEL: "parallel", Operator.LOOP: "loop"}
    provenance = {}

    def export(node, path="tree:0"):
        if node.children:
            if node.operator not in names:
                raise ValueError(f"Unsupported cleaned operator: {node.operator}")
            return dict(operator=names[node.operator], children=[export(child, f"{path}.{i}") for i, child in enumerate(node.children)])
        provenance[path] = [item["id"] for item in raw_nodes if item["label"] == node.label]
        return dict(label=node.label)

    result = export(tree)
    from .execution import ExecutionNet
    ExecutionNet(result)  # Validate support before publishing a compiled model.
    return dict(tree=result, provenance=dict(raw_hash=task["raw_hash"],
        tree_hash=fingerprint(result), raw_node_candidates=provenance,
        representation="legacy_cleaned_process_tree", pm4py_version=pm4py.__version__,
        compiler_code_hash=compiler_signature(),
        exact_raw_node_identity_preserved=False))


def compiler_worker(pipe, config, stage):
    pipe.send(("ready", None))
    while True:
        task = pipe.recv()
        try:
            pipe.send(("ok", compile_model(task)))
        except Exception as exc:
            pipe.send(("error", f"{type(exc).__name__}: {exc}"))

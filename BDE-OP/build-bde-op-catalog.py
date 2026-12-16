"""Index source BPMN models and compile the models referenced by fixed splits."""
import argparse
import json
from pathlib import Path

from filelock import FileLock

from process_evidence.sources import Catalog, compiler_signature, compiler_worker, index_sources


def compile_catalog(catalog, timeout, limit, source=None, retry_failed=False):
    from process_evidence.isolated_worker import IsolatedWorker
    worker = IsolatedWorker({}, "compile", target=compiler_worker)
    count = 0
    try:
        if retry_failed:
            catalog.db.execute("UPDATE models SET compile_status='pending' WHERE status='matched' AND compile_status NOT IN ('pending','ok') AND (? IS NULL OR source=?)", (source, source))
        signature = compiler_signature()
        for row in catalog.db.execute("SELECT source,original_id,provenance FROM models WHERE compile_status='ok'").fetchall():
            if json.loads(row["provenance"]).get("compiler_code_hash") != signature:
                catalog.db.execute("UPDATE models SET compile_status='pending' WHERE source=? AND original_id=?", (row["source"], row["original_id"]))
        catalog.db.commit()
        # Queue identifiers only. Loading all raw JSON payloads at once consumes
        # gigabytes even for a small --limit pilot on the 30k-model catalog.
        tasks = catalog.db.execute("SELECT source,original_id FROM models WHERE status='matched' AND compile_status='pending' AND (? IS NULL OR source=?) ORDER BY source,original_id", (source, source)).fetchall()
        scheduled = tasks[:limit] if limit else tasks
        for reference in scheduled:
            task = catalog.get(reference["source"], reference["original_id"])
            status, result = worker.run(task, timeout)
            if status == "ok":
                catalog.db.execute("UPDATE models SET tree=?,provenance=?,compile_status='ok',error=NULL WHERE source=? AND original_id=?",
                    (json.dumps(result["tree"], ensure_ascii=False), json.dumps(result["provenance"], ensure_ascii=False), task["source"], task["original_id"]))
            else:
                catalog.db.execute("UPDATE models SET compile_status=?,error=? WHERE source=? AND original_id=?",
                    (status, str(result), task["source"], task["original_id"]))
            catalog.db.commit()
            count += 1
            if count % 25 == 0 or status != "ok":
                print(f"Compiled {count}/{min(len(tasks), limit) if limit else len(tasks)}; {task['source']}:{task['original_id']} {status}", flush=True)
    finally:
        worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("index", "compile", "report"))
    parser.add_argument("--catalog", type=Path, default=Path("artifacts/process_evidence/catalog.sqlite"))
    parser.add_argument("--protocol", type=Path, default=Path("dataset/protocol_100k"))
    parser.add_argument("--bpmai", type=Path, default=Path("dataset/BPMAI/models"))
    parser.add_argument("--fbpm", type=Path, default=Path("dataset/FBPM"))
    parser.add_argument("--sap", type=Path, default=Path("dataset/sap_sam/models"))
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--source", choices=("BPMAI", "FBPM", "SAP-SAM"))
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if args.timeout <= 0 or (args.limit is not None and args.limit < 1):
        parser.error("timeout and limit must be positive")
    path = args.catalog.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock", timeout=0):
        catalog = Catalog(path, readonly=args.stage == "report")
        try:
            if args.stage == "index":
                files = sorted(args.protocol.glob("*.jsonl"))
                if not files:
                    raise FileNotFoundError(f"No protocol JSONL files in {args.protocol}")
                catalog.bind_protocol(files)
                index_sources(catalog, args.bpmai, args.fbpm, args.sap)
            elif args.stage == "compile":
                compile_catalog(catalog, args.timeout, args.limit, args.source, args.retry_failed)
            print(json.dumps(catalog.report(), ensure_ascii=False, indent=2))
        finally:
            catalog.close()


if __name__ == "__main__":
    main()

"""Download and verify official Base weights; never load a GPU or start training."""
from __future__ import annotations

import hashlib
import argparse
import json
import os
from pathlib import Path
import sys
import time
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "Qwen2.5-3B"
MODEL_ID = "Qwen/Qwen2.5-3B"
REVISION = "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"
FILES = ("config.json", "generation_config.json", "model.safetensors.index.json",
         "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
         "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "LICENSE", "README.md")


def write_json(path, value):
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def status(state, **details):
    write_json(MODEL / "deployment_status.json", dict(model_id=MODEL_ID, revision=REVISION,
        checkpoint_kind="Base", status=state, model_directory=str(MODEL),
        checked_at_utc=datetime.now(timezone.utc).isoformat(), **details))


def prepare_target():
    if MODEL.resolve() != (ROOT.resolve() / "Qwen2.5-3B"):
        raise ValueError("Model target resolves outside the designated Base directory.")
    if MODEL.exists():
        markers = [MODEL / name for name in ("deployment_status.json", "source_model.json")
                   if (MODEL / name).is_file()]
        if any(MODEL.iterdir()):
            if not markers or any(read_json(path).get("model_id") != MODEL_ID
                                  or read_json(path).get("revision") != REVISION for path in markers):
                raise ValueError("Nonempty unverified destination; existing files will not be overwritten.")
            allowed = set(FILES) | {"deployment_status.json", "source_model.json", ".cache", ".download.lock"}
            if any(path.name not in allowed for path in MODEL.iterdir()):
                raise ValueError("Unrelated files in destination; inspect before downloading.")
    MODEL.mkdir(parents=True, exist_ok=True)


def verify_file(path, entry):
    if not path.is_file() or path.stat().st_size != entry.size:
        raise ValueError("Missing or incomplete official file: " + path.name)
    expected_sha256 = getattr(entry.lfs, "sha256", None)
    digest = hashlib.sha256() if expected_sha256 else hashlib.sha1()
    if not expected_sha256:
        digest.update(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    expected = expected_sha256 or entry.blob_id
    if digest.hexdigest() != expected:
        raise ValueError("Official file checksum mismatch: " + path.name)
    return dict(bytes=entry.size, algorithm="sha256" if expected_sha256 else "git-blob-sha1", digest=expected)


def modelscope_files(metadata):
    """Public Qwen-hosted transfer; every file is checked against the pinned HF revision."""
    chunk_size = 8 * 1024 * 1024
    cache = MODEL / ".cache/bde_op_modelscope"
    cache.mkdir(parents=True, exist_ok=True)
    origin = "https://modelscope.cn/models/Qwen/Qwen2.5-3B/resolve/master/"

    def fetch(name, start=None, end=None):
        for attempt in range(5):
            try:
                headers = {"User-Agent": "BDE-OP-Qwen-Base-download"}
                if start is not None:
                    headers["Range"] = f"bytes={start}-{end}"
                suffix = "?bde_op_chunk=" + str(start) if start is not None else ""
                request = urllib.request.Request(origin + name + suffix, headers=headers)
                with urllib.request.urlopen(request, timeout=20) as response:
                    expected_size = end - start + 1 if start is not None else metadata[name].size
                    if start is not None and (response.status != 206 or response.headers.get("Content-Range")
                            != f"bytes {start}-{end}/{metadata[name].size}"):
                        raise ValueError("Unexpected HTTP range for " + name)
                    payload = response.read(expected_size + 1)
                    if len(payload) != expected_size:
                        raise ValueError("Incomplete transfer for " + name)
                    return payload
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(min(2 ** attempt, 8))

    for name in FILES:
        target = MODEL / name
        if target.exists():
            try:
                verify_file(target, metadata[name])
                print("Existing file verified: " + name, flush=True)
                continue
            except ValueError:
                raise ValueError("An existing completed file differs from the official checkpoint: " + name)
        if not name.endswith(".safetensors"):
            temporary = cache / (name + ".part")
            temporary.write_bytes(fetch(name))
            verify_file(temporary, metadata[name])
            os.replace(temporary, target)
            continue
        partial, progress = cache / (name + ".part"), cache / (name + ".json")
        size = metadata[name].size
        count = (size + chunk_size - 1) // chunk_size
        identity = dict(model_id=MODEL_ID, revision=REVISION, filename=name, size=size,
                        sha256=getattr(metadata[name].lfs, "sha256", None), chunk_size=chunk_size)
        completed = set()
        if progress.exists():
            saved = read_json(progress)
            if saved.get("identity") != identity or not partial.is_file() or partial.stat().st_size != size:
                raise ValueError("Partial download identity changed: " + name)
            completed = set(saved["completed"])
            if not all(type(index) is int and 0 <= index < count for index in completed):
                raise ValueError("Invalid chunk receipt.")
        missing = iter(index for index in range(count) if index not in completed)
        with partial.open("r+b" if partial.exists() else "w+b") as stream:
            stream.truncate(size)
            with ThreadPoolExecutor(max_workers=4) as pool:
                pending = {}
                def submit_next():
                    index = next(missing, None)
                    if index is not None:
                        start = index * chunk_size
                        pending[pool.submit(fetch, name, start, min(size - 1, start + chunk_size - 1))] = index
                for _ in range(4):
                    submit_next()
                last_report = time.monotonic()
                while pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        index = pending.pop(future)
                        stream.seek(index * chunk_size)
                        stream.write(future.result())
                        stream.flush()
                        completed.add(index)
                        write_json(progress, dict(identity=identity, completed=sorted(completed)))
                        submit_next()
                    if time.monotonic() - last_report >= 10 or len(completed) == count:
                        received = sum(min(chunk_size, size - index * chunk_size) for index in completed)
                        print(f"{name}: {received / size:.1%} ({received / 1e9:.2f}/{size / 1e9:.2f} GB)", flush=True)
                        last_report = time.monotonic()
        verify_file(partial, metadata[name])
        os.replace(partial, target)
        print("Weight SHA256 verified: " + name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("huggingface", "modelscope"), default="huggingface",
                        help="Transfer endpoint; both are verified against pinned official Hugging Face hashes.")
    args = parser.parse_args()
    # The local Xet transfer stalled before receiving any weight bytes. Use
    # the Hub's standard HTTPS transfer with official checksum verification.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from filelock import FileLock
    from huggingface_hub import snapshot_download
    from huggingface_hub.hf_api import ModelInfo
    prepare_target()
    with FileLock(str(MODEL / ".download.lock"), timeout=0):
        status("downloading", weights_downloaded=False, training_started=False, transfer_source=args.source)
        print("Official Base model: " + MODEL_ID, flush=True)
        print("Pinned revision: " + REVISION, flush=True)
        print("Download destination: " + str(MODEL), flush=True)
        try:
            for attempt in range(5):
                try:
                    request = urllib.request.Request(
                        f"https://huggingface.co/api/models/{MODEL_ID}/revision/{REVISION}?blobs=true",
                        headers={"User-Agent": "BDE-OP-official-model-verification"})
                    with urllib.request.urlopen(request, timeout=20) as response:
                        info = ModelInfo(**json.load(response))
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(min(2 ** attempt, 8))
            metadata = {entry.rfilename: entry for entry in info.siblings}
            if info.id != MODEL_ID or info.sha != REVISION or any(name not in metadata for name in FILES):
                raise ValueError("Unexpected official model identity or incomplete file listing.")
            print(f"Official files total: {sum(metadata[name].size for name in FILES):,} bytes", flush=True)
            if args.source == "modelscope":
                modelscope_files(metadata)
            else:
                snapshot_download(repo_id=MODEL_ID, revision=REVISION, local_dir=str(MODEL), token=False,
                                  allow_patterns=list(FILES), max_workers=2)
            receipts = {}
            for name in FILES:
                print("Verifying official checksum: " + name, flush=True)
                receipts[name] = verify_file(MODEL / name, metadata[name])
            config = read_json(MODEL / "config.json")
            if (config.get("model_type") != "qwen2" or config.get("hidden_size") != 2048
                    or config.get("num_hidden_layers") != 36):
                raise ValueError("Unexpected Qwen2.5-3B architecture.")
            shards = set(read_json(MODEL / "model.safetensors.index.json")["weight_map"].values())
            if shards != {name for name in FILES if name.endswith(".safetensors")}:
                raise ValueError("Weight index differs from downloaded shards.")
            # Use the actual downloaded tokenizer without initializing model weights.
            import torch  # Windows native-library import order used throughout this project.
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True, trust_remote_code=False)
            text = "Business process trace: [receive request,approve request,archive request]"
            encoded = tokenizer(text, add_special_tokens=False)["input_ids"]
            if not encoded or tokenizer.decode(encoded) != text:
                raise ValueError("Local tokenizer round-trip failed.")
            provenance = dict(model_id=MODEL_ID, revision=REVISION, checkpoint_kind="Base",
                official_model_page="https://huggingface.co/" + MODEL_ID, verified_files=receipts,
                transfer_source=args.source, transfer_repository="Qwen/Qwen2.5-3B")
            write_json(MODEL / "source_model.json", provenance)
            status("downloaded_and_verified", weights_downloaded=True, official_checksums_verified=True,
                   tokenizer_verified=True, gpu_model_loaded=False, training_started=False, transfer_source=args.source)
            print("COMPLETE: official Qwen2.5-3B BASE files and tokenizer verified.", flush=True)
            print("Model saved to: " + str(MODEL), flush=True)
            print("No GPU weights loaded; no training started; original Instruct model preserved.", flush=True)
        except BaseException as error:
            status("incomplete", weights_downloaded=False, error_type=type(error).__name__,
                   training_started=False, resume="Rerun: python -B -u -m experiments.qwen_base.download --source " + args.source)
            raise


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    main()

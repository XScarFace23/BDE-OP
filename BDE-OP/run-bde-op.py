"""Run the fixed BDE-OP joint D1/D2 experiment, preserving every existing result.

Only main() starts work. --help and --summary-only never load model weights.
The child training/evaluation scripts run sequentially in separate processes.
"""
from __future__ import annotations

import argparse
import codecs
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


PROJECT = Path(__file__).resolve().parent
PROTOCOL_FILES = ("train_D1", "test_D1", "test_D1_cause",
                  "train_D2", "test_D2", "test_D2_cause")
SETTINGS = dict(max_length=2048, epochs=1, batch_size=1,
                gradient_accumulation_steps=32, learning_rate=5e-5,
                seed=42, expected_rows=100000, max_new_tokens=128)
PREFLIGHT = """
import importlib.metadata, json, sys
import torch
import datasets, transformers, peft, accelerate, bitsandbytes, rouge, sklearn
assert sys.version_info[:2] == (3, 11), 'Use the project Python 3.11 environment'
assert torch.cuda.is_available(), 'CUDA GPU is unavailable; stop before preparation/training'
from qwen_common import model_dtype, runtime_info
info = runtime_info(model_dtype())
info['interpreter'] = sys.executable
info['packages'] = {n: importlib.metadata.version(n) for n in (
    'transformers', 'datasets', 'peft', 'accelerate', 'bitsandbytes', 'rouge', 'scikit-learn')}
with open(sys.argv[1], 'w', encoding='utf-8') as stream:
    json.dump(info, stream, ensure_ascii=False, indent=2)
print(json.dumps(info, ensure_ascii=False, indent=2))
"""


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    temporary = Path(str(path)+".writing")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    os.replace(temporary, path)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            result.update(chunk)
    return result.hexdigest()


def receipt(paths):
    return {str(Path(p).resolve()): sha256(p) for p in paths}


def configure_environment(run, project=PROJECT):
    """Use a short relative datasets cache to avoid its doubled Windows lock path."""
    for name in ("configs", "evidence/joint", "checkpoints", "adapters", "results", "logs", "hf", "ds", "tmp", "torch"):
        (run/name).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HF_HOME=str(run/"hf"),
               HF_DATASETS_CACHE=os.path.relpath(run/"ds", project),
               TORCH_HOME=str(run/"torch"), TEMP=str(run/"tmp"), TMP=str(run/"tmp"),
               PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
               HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    return env


def snapshot_configs(project, run):
    for name in ("joint.json", "knowledge_D1.json", "knowledge_D2.json", "ontology_schema.json"):
        source, saved = project/"configs/bde_op"/name, run/"configs"/name
        if saved.exists():
            if source.read_bytes() != saved.read_bytes():
                raise ValueError(f"Config snapshot differs: {saved}. Preserve this run and use another output directory.")
        else:
            with saved.open("xb") as stream:
                stream.write(source.read_bytes())


def experiment_recipe(project, run, model=None, settings=None):
    sources = [project/"dataset/protocol_100k"/(name+".jsonl") for name in PROTOCOL_FILES]
    catalog = project/"artifacts/process_evidence/catalog.sqlite"
    wal = Path(str(catalog)+"-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("Catalog has uncheckpointed changes; finish catalog preparation first.")
    model = Path(model or project/"Qwen2.5-3B").resolve()
    settings = settings or SETTINGS
    model_config = read_json(model/"config.json")
    if model_config.get("model_type") != "qwen2" or model_config.get("eos_token_id") != 151643:
        raise ValueError("BDE-OP rerun requires the local Qwen2.5-3B Base checkpoint.")
    index = read_json(model/"model.safetensors.index.json")
    shards = sorted(set(index["weight_map"].values()))
    for name in shards:
        if not (model/name).is_file() or (model/name).stat().st_size == 0:
            raise FileNotFoundError(f"Missing model shard: {model/name}")
    code = set(project.glob("*.py"))
    for folder in ("bde_op", "process_evidence", "conversion", "labelparser", "experiments/qwen_base"):
        code.update((project/folder).rglob("*.py"))
    return dict(runner_version=1, method="bde_op_v1", project=str(project), output=str(run),
                settings=settings, model_path=str(model), model_id="Qwen/Qwen2.5-3B", checkpoint_kind="Base",
                numeric_policy=dict(fp16_initial_gradient_scale=256.0),
                serialization="bde-op-qwen-base-text-v1",
                protocol_sha256=receipt(sources), catalog_sha256=sha256(catalog),
                code_sha256=receipt(sorted(code)),
                config_sha256=receipt(sorted((run/"configs").glob("*.json"))),
                model_metadata_sha256=receipt([model/n for n in (
                    "config.json", "generation_config.json", "model.safetensors.index.json",
                    "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")]),
                model_shards={name: dict(bytes=(model/name).stat().st_size,
                                        mtime_ns=(model/name).stat().st_mtime_ns) for name in shards},
                note="Weight shards recorded by size/mtime; other bound inputs use SHA-256. No resampling or automatic hyperparameter changes.")


def bind_recipe(path, current):
    if path.exists():
        if read_json(path) != current:
            raise ValueError("Run inputs/code/settings changed. Preserve first_round; use a new output directory for a new experiment.")
    else:
        write_json(path, current)


def latest_checkpoint(directory):
    candidates = sorted((p for p in directory.glob("checkpoint-*")
                         if p.is_dir() and p.name.removeprefix("checkpoint-").isdigit()),
                        key=lambda p: int(p.name.split("-")[-1]), reverse=True)
    for path in candidates:
        required = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "training_args.bin", "adapter_config.json")
        if not all((path/n).is_file() and (path/n).stat().st_size for n in required):
            continue
        if not any((path/n).is_file() and (path/n).stat().st_size for n in ("adapter_model.safetensors", "adapter_model.bin")):
            continue
        if not any(path.glob("rng_state*.pth")):
            continue
        state = read_json(path/"trainer_state.json")
        if state.get("global_step") == int(path.name.split("-")[-1]):
            return path
    raise ValueError(f"No complete checkpoint to resume in {directory}. Preserve its contents; inspect the failure before restarting.")


class Runner:
    def __init__(self, run, env, project=PROJECT):
        self.run, self.env, self.project = run, env, project
        self.state_path = run/"run_state.json"
        self.state = read_json(self.state_path) if self.state_path.exists() else dict(steps={})

    def save(self):
        self.state["updated_at"] = stamp()
        write_json(self.state_path, self.state)

    def completed(self, name, outputs):
        previous = self.state["steps"].get(name, {})
        if previous.get("status") != "completed":
            return False
        if previous.get("outputs_sha256") != receipt(outputs):
            raise ValueError(f"Completed output changed: {name}; preserve the directory and inspect it.")
        print(f"SKIP completed: {name}", flush=True)
        return True

    def execute(self, name, arguments, outputs=()):
        log = self.run/"logs"/(name+"-"+datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d-%H%M%S-%f")+".txt")
        command = [sys.executable, "-B", "-u", *map(str, arguments)]
        print(f"\n{'='*64}\nSTART: {name}\n{'='*64}", flush=True)
        entry = dict(status="running", started_at=stamp(), command=command, log=str(log))
        self.state["status"], self.state["active_step"] = "running", name
        self.state["steps"][name] = entry
        self.save()
        process = None
        try:
            with log.open("xb") as stream:
                stream.write((subprocess.list2cmdline(command)+"\n\n").encode("utf-8"))
                process = subprocess.Popen(command, cwd=self.project, env=self.env,
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                try:
                    while chunk := process.stdout.read1(8192):
                        stream.write(chunk)
                        stream.flush()
                        sys.stdout.write(decoder.decode(chunk))
                        sys.stdout.flush()
                    sys.stdout.write(decoder.decode(b"", final=True))
                    code = process.wait()
                finally:
                    process.stdout.close()
                if code:
                    raise RuntimeError(f"{name} failed (exit {code}). See {log}")
            entry.update(status="completed", finished_at=stamp(), outputs_sha256=receipt(outputs))
            self.save()
        except BaseException as exc:
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait()
            entry.update(status="failed", finished_at=stamp(), error=str(exc))
            self.state["status"] = "stopped"
            self.save()
            raise


def prepare_evidence(runner, config):
    run, project = runner.run, runner.project
    for name in PROTOCOL_FILES:
        protocol = name.split("_")[1]
        source = project/"dataset/protocol_100k"/(name+".jsonl")
        target = run/"evidence/joint"/(name+".jsonl")
        manifest = Path(str(target)+".manifest.json")
        common = ["--protocol_dir", project/"dataset/protocol_100k",
                  "--catalog", project/"artifacts/process_evidence/catalog.sqlite",
                  "--config", config, "--ontology", run/"configs"/f"knowledge_{protocol}.json",
                  "--input", source, "--output", target]
        if not target.exists():
            if manifest.exists():
                raise ValueError(f"Evidence file missing but manifest exists: {target}")
            resume = ["--resume"] if Path(str(target)+".partial").exists() else []
            runner.execute(name+"-prepare", [project/"prepare-bde-op.py", "augment", *common, *resume], [target, manifest])
        # Revalidate existing evidence; never silently trust only the filename.
        runner.execute(name+"-validate", [project/"prepare-bde-op.py", "validate", *common])


def adapter_outputs(adapter):
    return [adapter/"adapter_config.json", adapter/"adapter_model.safetensors",
            adapter/"evidence_recipe.json", adapter/"tokenizer_config.json"]


def train_and_evaluate(runner, protocol, config, resume_training=False, model=None, settings=None):
    run, project = runner.run, runner.project
    settings = settings or SETTINGS
    model = Path(model or project/"Qwen2.5-3B")
    lower = protocol.lower()
    adapter, checkpoints = run/"adapters"/lower, run/"checkpoints"/lower
    knowledge = run/"configs"/f"knowledge_{protocol}.json"
    common = ["--model_path", model, "--evidence_config", config,
              "--ontology", knowledge, "--max_length", settings["max_length"],
              "--batch_size", settings["batch_size"]]
    if not runner.completed(lower+"-train", adapter_outputs(adapter)):
        if adapter.exists():
            raise ValueError(f"Unrecorded or unfinished adapter already exists: {adapter}. It will not be overwritten.")
        resume = []
        if checkpoints.exists():
            if not resume_training:
                raise ValueError(f"Training directory exists: {checkpoints}. Use --resume-training to explicitly resume a complete checkpoint.")
            latest = latest_checkpoint(checkpoints)
            print(f"RESUME {protocol}: {latest}", flush=True)
            resume = ["--resume_from_checkpoint", latest]
        runner.execute(lower+"-train", [project/"fine-tune-qwen.py", *common,
            "--train_path", run/"evidence/joint"/f"train_{protocol}.jsonl",
            "--output_dir", checkpoints, "--adapter_path", adapter,
            *[value for key in ("epochs", "gradient_accumulation_steps", "learning_rate", "seed", "expected_rows")
              for value in ("--"+key, settings[key])], *resume], adapter_outputs(adapter))
    for task, suffix in (("detection", ""), ("cause", "_cause")):
        output = run/"results"/f"{lower}-{task}.jsonl"
        outputs = [output, Path(str(output)+".metrics.json")]
        if runner.completed(lower+"-"+task, outputs):
            continue
        if any(p.exists() for p in outputs):
            raise ValueError(f"Unrecorded evaluation output exists: {output}; it will not be overwritten.")
        runner.execute(lower+"-"+task, [project/"eval-qwen.py", *common,
            "--adapter_path", adapter, "--data_path", run/"evidence/joint"/f"test_{protocol}{suffix}.jsonl",
            "--task", task, "--max_new_tokens", settings["max_new_tokens"],
            "--output_path", output, *(["--check_explanations"] if task == "cause" else [])], outputs)


def summarize(run):
    detection, causes, sources = [], [], {}
    for protocol in ("d1", "d2"):
        for task in ("detection", "cause"):
            path = run/"results"/f"{protocol}-{task}.jsonl.metrics.json"
            metrics = read_json(path)
            expected = 10000 if task == "detection" else 5000
            if metrics["task"] != task or metrics["samples"] != expected:
                raise ValueError(f"Unexpected evaluation task/count: {path}")
            sources[str(path)] = sha256(path)
            scores = metrics["scores"]
            if task == "detection":
                detection.append(dict(protocol=protocol.upper(), samples=expected, **scores))
            else:
                for metric in ("rouge-2", "rouge-l"):
                    causes.append(dict(protocol=protocol.upper(), metric=metric.upper(), samples=expected,
                                       precision=scores[metric]["p"], recall=scores[metric]["r"], f1=scores[metric]["f"]))
    for name, rows in (("detection-summary.csv", detection), ("cause-summary.csv", causes)):
        with (run/"results"/name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(run/"results/summary.json", dict(detection=detection, cause=causes,
                                               raw_metric_range="0..1", metrics_sha256=sources))
    label = "BDE-OP"
    recipe_path = run/"run_recipe.json"
    if recipe_path.exists():
        saved = read_json(recipe_path)
        if saved.get("checkpoint_kind") == "Base":
            label += " | Qwen2.5-3B Base + ontology + graph"
        label += f" | seed={saved['settings']['seed']}"
    lines = [label + " - detection (percent)",
             f"{'Protocol':<10}{'Prec.':>10}{'Rec.':>10}{'F1':>10}{'Acc.':>10}"]
    for row in detection:
        lines.append(f"{row['protocol']:<10}"+"".join(f"{row[k]*100:>10.2f}" for k in ("precision", "recall", "f1", "accuracy")))
    lines += ["", label + " - explanation (percent)",
              f"{'Protocol':<10}{'Metric':<12}{'Prec.':>10}{'Rec.':>10}{'F1':>10}"]
    for row in causes:
        lines.append(f"{row['protocol']:<10}{row['metric']:<12}"+"".join(f"{row[k]*100:>10.2f}" for k in ("precision", "recall", "f1")))
    text = "\n".join(lines)+"\n"
    (run/"results/summary.txt").write_text(text, encoding="utf-8")
    print("\n"+text, flush=True)


def reuse_evidence(source, run):
    """Reuse fixed model-independent evidence; all six files are revalidated."""
    source = Path(source).resolve()
    for name in ("joint.json", "knowledge_D1.json", "knowledge_D2.json", "ontology_schema.json"):
        if (source/"configs"/name).read_bytes() != (run/"configs"/name).read_bytes():
            raise ValueError("Evidence source configuration differs: " + name)
    for name in PROTOCOL_FILES:
        original = source/"evidence/joint"/(name+".jsonl")
        manifest = Path(str(original)+".manifest.json")
        target = run/"evidence/joint"/original.name
        expected = read_json(manifest)["output_sha256"]
        if sha256(original) != expected:
            raise ValueError("Evidence source changed: " + str(original))
        if target.exists():
            if sha256(target) != expected:
                raise ValueError("Existing rerun evidence changed: " + str(target))
        else:
            try:
                os.link(original, target)
            except OSError:
                shutil.copyfile(original, target)
        destination = Path(str(target)+".manifest.json")
        if destination.exists():
            if destination.read_bytes() != manifest.read_bytes():
                raise ValueError("Existing evidence manifest changed: " + str(destination))
        else:
            shutil.copyfile(manifest, destination)
        print("Reused fixed evidence: " + name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-path", type=Path, default=PROJECT/"Qwen2.5-3B")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--evidence-run", type=Path, help="Reuse and revalidate fixed joint evidence from a completed BDE-OP run.")
    parser.add_argument("--plan", action="store_true", help="Show model, settings and output without loading weights or writing files.")
    parser.add_argument("--resume-training", action="store_true", help="Explicitly resume the latest complete checkpoint, without changing any settings.")
    parser.add_argument("--summary-only", action="store_true", help="Read four existing metric files and print/save summaries; no training or inference.")
    args = parser.parse_args()
    run = (args.output_dir or PROJECT/"runs"/f"seed-{args.seed}").resolve()
    model = args.model_path.resolve()
    settings = dict(SETTINGS, seed=args.seed)
    immutable = PROJECT/"dataset"
    if run == PROJECT or run == immutable or immutable in run.parents:
        raise ValueError("Use a dedicated output directory outside dataset.")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if args.evidence_run and (run == args.evidence_run.resolve() or run in args.evidence_run.resolve().parents):
        raise ValueError("Use a separate output from the evidence source.")
    if args.plan:
        print(json.dumps(dict(method="BDE-OP", model_path=str(model), checkpoint_kind="Base",
            ontology=True, graph=True, settings=settings, output=str(run),
            evidence_run=str(args.evidence_run.resolve()) if args.evidence_run else None), indent=2))
        return
    if args.summary_only:
        summarize(run)
        return
    protected = [model, PROJECT/"artifacts"]
    if any(run == path or path in run.parents or run in path.parents for path in protected):
        raise ValueError("Use a new dedicated output; existing models and experiments are preserved.")
    env = configure_environment(run)
    env["HF_DATASETS_CACHE"] = ".cache/ds/bde-op-" + hashlib.sha256(str(run).encode()).hexdigest()[:8]
    from filelock import FileLock
    with FileLock(str(run/".runner.lock"), timeout=0):
        snapshot_configs(PROJECT, run)
        print("Checking fixed input/code fingerprints; no model weights are loaded here.", flush=True)
        recipe = experiment_recipe(PROJECT, run, model, settings)
        recipe["evidence_source"] = str(args.evidence_run.resolve()) if args.evidence_run else None
        bind_recipe(run/"run_recipe.json", recipe)
        runner = Runner(run, env)
        try:
            runner.execute("preflight", ["-c", PREFLIGHT, run/"runtime.json"], [run/"runtime.json"])
            if not runner.completed("base-model-check", [run/"base_model_check.json"]):
                runner.execute("base-model-check", ["-m", "experiments.qwen_base.check",
                    "--model-path", model, "--output", run/"base_model_check.json"], [run/"base_model_check.json"])
            if args.evidence_run:
                reuse_evidence(args.evidence_run, run)
            prepare_evidence(runner, run/"configs/joint.json")
            for protocol in ("D1", "D2"):
                train_and_evaluate(runner, protocol, run/"configs/joint.json", args.resume_training, model, settings)
            summarize(run)
            runner.state.update(status="completed", active_step=None, finished_at=stamp())
            runner.save()
            print(f"COMPLETE. Results: {run/'results'}", flush=True)
        except BaseException:
            runner.state["status"] = "stopped"
            runner.save()
            print(f"STOPPED. Preserve this directory: {run}", file=sys.stderr, flush=True)
            raise


if __name__ == "__main__":
    main()

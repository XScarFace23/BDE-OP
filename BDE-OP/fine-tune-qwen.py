"""QLoRA fine-tuning of Qwen2.5-3B on the BDE-OP trace dataset.

Example:
    python fine-tune-qwen.py --train_path runs/seed-43/evidence/joint/train_D1.jsonl \
        --model_path Qwen/Qwen2.5-3B
"""

from __future__ import annotations

import argparse
import math
import os
import json
from pathlib import Path

import torch  # Load native Torch libraries before Arrow/SentencePiece on Windows.
import datasets
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

from qwen_common import load_4bit_model, load_tokenizer, configure_base_scaler
from bde_op_quality import tokenize_checked
from training_progress import TrainingProgress


tokenize_example = tokenize_checked


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path", default="Qwen2.5-3B",
        help="Local Qwen checkpoint or a Hugging Face model id.",
    )
    parser.add_argument(
        "--train_path", required=True,
        help="Prepared BDE-OP training JSONL (trace, label, cause fields).",
    )
    parser.add_argument("--output_dir", default="runs/manual/checkpoints")
    parser.add_argument("--adapter_path", default="runs/manual/adapter")
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--resume_from_checkpoint", default=None)
    parser.add_argument("--expected_rows", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evidence_config", default=None,
                        help="Optional evidence switches. Omit for the original trace-only baseline.")
    parser.add_argument("--ontology", default="configs/evidence/ontology.json")
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.isfile(args.train_path):
        raise FileNotFoundError(
            f"Training dataset not found: {args.train_path}. "
            "Use prepare-bde-op.py augment to prepare a training split."
        )

    if min(args.batch_size, args.gradient_accumulation_steps, args.expected_rows, args.max_length) < 1 or args.epochs <= 0:
        raise ValueError("Training sizes must be positive")
    set_seed(args.seed)
    evidence_config = ontology = recipe = None
    if args.evidence_config:
        from bde_op.runtime import load_backend, load_ontology
        evidence_config, evidence_backend = load_backend(args.evidence_config)
        ontology = load_ontology(evidence_config, args.ontology)
        if evidence_config.ontology or evidence_config.graph:
            if Path(args.adapter_path).exists():
                raise FileExistsError("Use a NEW adapter_path to preserve existing baseline/enhancement adapters")
            if Path(args.output_dir).exists() and not args.resume_from_checkpoint:
                raise FileExistsError("Use a NEW output_dir, or explicitly resume a matching enhancement run")
            recipe = evidence_backend.artifact_recipe(args.train_path, evidence_config, ontology)
            if getattr(evidence_config, "method", None) == "bde_op_v1" and recipe["training_artifact"]["source_role"] != "train":
                raise ValueError("BDE-OP training requires a training artifact; test files cannot be used for fine-tuning")
            recipe["training"] = dict(model_path=args.model_path, max_length=args.max_length,
                seed=args.seed, epochs=args.epochs, learning_rate=args.learning_rate,
                batch_size=args.batch_size, gradient_accumulation_steps=args.gradient_accumulation_steps,
                lora_r=8, lora_alpha=16, lora_dropout=0.1, target_modules=["q_proj", "v_proj"])
            if recipe["training_artifact"]["counts"]["rows"] != args.expected_rows:
                raise ValueError("Evidence artifact row count does not match --expected_rows")
            recipe_path = Path(args.output_dir) / "evidence_recipe.json"
            if args.resume_from_checkpoint:
                if not recipe_path.exists() or json.loads(recipe_path.read_text(encoding="utf-8")) != recipe:
                    raise ValueError("Resume needs the identical evidence training artifact/recipe")
            Path(args.output_dir).mkdir(parents=True, exist_ok=True)
            recipe_path.write_text(json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_path = Path(args.train_path).parent / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["accepted"] != args.expected_rows or manifest["max_length"] > args.max_length:
            raise ValueError("Training settings do not match the validated dataset manifest")
    tokenizer = load_tokenizer(args.model_path, padding_side="right")
    raw = datasets.load_dataset("json", data_files=args.train_path, split="train")
    if len(raw) != args.expected_rows:
        raise ValueError(f"Expected {args.expected_rows:,} rows; found {len(raw):,}")
    required = {"trace", "label", "cause"}
    missing = required - set(raw.column_names)
    if missing:
        raise ValueError(f"Training JSONL is missing required fields: {sorted(missing)}")
    def encode_row(row):
        if evidence_config is None:
            return tokenize_example(row, tokenizer, args.max_length)
        return evidence_backend.tokenize_evidence(row, tokenizer, args.max_length, evidence_config, ontology)

    train = raw.shuffle(seed=args.seed).map(
        encode_row,
        remove_columns=raw.column_names,
        desc="Tokenizing BDE-OP training data",
    )
    if evidence_config is not None:
        evidence_kinds = evidence_backend.PROMPT_EVIDENCE_KINDS
        kind_fields = [f"shown_{kind}_items" for kind in evidence_kinds]
        semantic_flags = [value > 0 for value in train["shown_model_semantics_items"]]
        graph_flags = [summary + deviations > 0 for summary, deviations in zip(
            train["shown_alignment_summary_items"], train["shown_alignment_deviation_items"])]
        token_report = dict(rows=len(train), rows_with_evidence=sum(x > 0 for x in train["evidence_items"]),
                            rows_with_budget_omission=sum(train["evidence_omitted"]),
                            rows_with_model_semantics=sum(semantic_flags),
                            rows_with_graph_evidence=sum(graph_flags),
                            rows_with_both_semantics_and_graph=sum(
                                semantic and graph for semantic, graph in zip(semantic_flags, graph_flags)),
                            shown_items_by_kind={kind: sum(train[field])
                                for kind, field in zip(evidence_kinds, kind_fields)})
        print("Evidence token budget report:", token_report)
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.output_dir) / "evidence_token_report.json").write_text(json.dumps(token_report, indent=2), encoding="utf-8")
        train = train.remove_columns(["evidence_items", "evidence_omitted", *kind_fields])
    updates_per_epoch = math.ceil(
        len(train) / (args.batch_size * args.gradient_accumulation_steps)
    )
    print(
        f"Training rows: {len(train):,}; effective batch: "
        f"{args.batch_size * args.gradient_accumulation_steps}; "
        f"updates/epoch: {updates_per_epoch:,}."
    )

    model, dtype = load_4bit_model(args.model_path)
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            # Qwen uses the same projection names as the original Llama code.
            target_modules=["q_proj", "v_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    use_bf16 = dtype == torch.bfloat16
    use_fp16 = dtype == torch.float16
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        seed=args.seed,
        data_seed=args.seed,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="polynomial",
        optim="paged_adamw_32bit",
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        save_strategy="steps",
        save_steps=1000,
        save_total_limit=3,
        logging_steps=10,
        logging_strategy="steps",
        logging_first_step=True,
        disable_tqdm=False,
        report_to="none",
        remove_unused_columns=False,
    )
    model.config.use_cache = False
    trainer = Trainer(
        model=model,
        callbacks=[TrainingProgress()],
        train_dataset=train,
        args=training_args,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        ),
    )
    configure_base_scaler(trainer, tokenizer)
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(args.adapter_path)
    tokenizer.save_pretrained(args.adapter_path)
    if recipe is not None:
        (Path(args.adapter_path) / "evidence_recipe.json").write_text(
            json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Qwen LoRA adapter to {args.adapter_path}")


if __name__ == "__main__":
    main()

"""Verify official Base files and two real optimizer updates before a full BDE-OP run."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile


def verify_files(model):
    provenance = json.loads((model / "source_model.json").read_text(encoding="utf-8"))
    if provenance.get("model_id") != "Qwen/Qwen2.5-3B" or provenance.get("checkpoint_kind") != "Base":
        raise ValueError("Expected verified Qwen/Qwen2.5-3B Base provenance.")
    for name, expected in provenance["verified_files"].items():
        path = model / name
        if path.stat().st_size != expected["bytes"]:
            raise ValueError("Base model file size changed: " + name)
        if expected["algorithm"] == "sha256":
            digest = hashlib.sha256()
        elif expected["algorithm"] == "git-blob-sha1":
            digest = hashlib.sha1()
            digest.update(f"blob {path.stat().st_size}\0".encode())
        else:
            raise ValueError("Unknown model checksum algorithm.")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected["digest"]:
            raise ValueError("Official Base model checksum mismatch: " + name)
        print("Verified Base file: " + name, flush=True)
    return provenance


def check(model, output):
    provenance = verify_files(model)
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed
    from bde_op_quality import tokenize_checked
    from qwen_common import (BASE_TEMPLATE, FP16_BASE_INITIAL_SCALE, configure_base_scaler,
        load_4bit_model, load_tokenizer, runtime_info)
    set_seed(43)
    tokenizer = load_tokenizer(str(model))
    if tokenizer.eos_token_id != 151643 or tokenizer.chat_template != BASE_TEMPLATE:
        raise ValueError("Base EOS or supervised task format mismatch.")
    rows = [tokenize_checked(dict(trace="[receive request,approve request]", label="normal", cause=""), tokenizer, 2048),
            tokenize_checked(dict(trace="[approve request,receive request]", label="anomalous",
                cause="approve request occurs before receive request."), tokenizer, 2048)]
    for row in rows:
        if 151643 not in [token for token in row["labels"] if token != -100]:
            raise ValueError("Base EOS must be supervised.")
    loaded, dtype = load_4bit_model(str(model))
    loaded = prepare_model_for_kbit_training(loaded, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})
    loaded = get_peft_model(loaded, LoraConfig(r=8, lora_alpha=16, lora_dropout=.1,
        target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM"))
    loaded.config.use_cache = False
    parameters = [(name, p) for name, p in loaded.named_parameters() if p.requires_grad]
    before = {name: p.detach().cpu().clone() for name, p in parameters}
    with tempfile.TemporaryDirectory(prefix="bde-op-base-check-", dir=output.parent) as temp:
        args = TrainingArguments(output_dir=temp, max_steps=2, per_device_train_batch_size=1,
            gradient_accumulation_steps=1, learning_rate=5e-5, optim="paged_adamw_32bit",
            fp16=dtype == torch.float16, bf16=dtype == torch.bfloat16,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=1, save_strategy="no", report_to="none", remove_unused_columns=False,
            seed=43, data_seed=43)
        trainer = Trainer(model=loaded, args=args, train_dataset=rows,
            data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt"))
        configure_base_scaler(trainer, tokenizer)
        result = trainer.train()
        changed = sum(not torch.equal(before[name], p.detach().cpu()) for name, p in parameters)
        finite = all(torch.isfinite(p).all().item() for _, p in parameters)
        if not changed or not finite or not torch.isfinite(torch.tensor(result.training_loss)).item():
            raise ValueError("Base smoke training failed: no finite adapter updates.")
        loaded.eval()
        prompt = tokenizer.apply_chat_template([
            dict(role="system", content="Classify the complete business process trace."),
            dict(role="user", content="[receive request,approve request]")],
            tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(next(loaded.parameters()).device)
        with torch.inference_mode():
            generated = loaded.generate(**inputs, max_new_tokens=8, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        report = dict(model_id=provenance["model_id"], checkpoint_kind="Base",
            revision=provenance["revision"], official_checksums_verified=True,
            smoke_optimizer_steps=trainer.state.global_step, changed_adapter_tensors=changed,
            finite_trainable_parameters=finite, training_loss=result.training_loss,
            fp16_initial_gradient_scale=FP16_BASE_INITIAL_SCALE, eos_token_id=151643,
            serialization="bde-op-qwen-base-text-v1", generation_smoke_passed=generated.shape[1] > inputs["input_ids"].shape[1],
            runtime=runtime_info(dtype), smoke_adapter_discarded=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    check(args.model_path.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()

"""Trainer callback for resumed-run progress, ETA, and loss logging."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

from transformers import TrainerCallback

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
    os.replace(temp, path)


class TrainingProgress(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        self.started = time.monotonic()
        self.start_step = state.global_step
        self.latest_loss = None
        self.update(args, state)

    def update(self, args, state, completed=False):
        if not state.is_world_process_zero:
            return
        elapsed = time.monotonic() - self.started
        steps = state.global_step - self.start_step
        remaining = max(0, state.max_steps - state.global_step)
        info = dict(
            stage="training",
            completed=completed,
            optimizer_steps=state.global_step,
            total_steps=state.max_steps,
            remaining_steps=remaining,
            elapsed_this_run_seconds=round(elapsed, 1),
            eta_seconds=round(elapsed / steps * remaining) if steps else None,
            epoch=state.epoch,
            loss=self.latest_loss,
            effective_batch=args.per_device_train_batch_size
            * args.gradient_accumulation_steps
            * args.world_size,
        )
        atomic_json(Path(args.output_dir) / "progress.json", info)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % args.logging_steps == 0 or state.global_step == self.start_step + 1:
            self.update(args, state)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and state.is_world_process_zero:
            self.latest_loss = logs.get("loss", self.latest_loss)
            path = Path(args.output_dir) / "metrics.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as out:
                out.write(json.dumps({"step": state.global_step, "epoch": state.epoch, **logs}) + "\n")
            self.update(args, state)

    def on_train_end(self, args, state, control, **kwargs):
        self.update(args, state, completed=True)

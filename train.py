"""Stage 1-2: load gpt-oss-20B with Unsloth, attach LoRA adapters, fine-tune.

Run this inside the GPU pod (Jupyter terminal or plain shell):

    python train.py

What happens, in order:

1. The base model is loaded through Unsloth. Unsloth patches the model at
   import time and loads the frozen weights in 4-bit, which is what makes a
   20B-parameter model practical on a single 24 GB GPU.
2. LoRA adapters are attached to the attention and MLP projections. Only
   these small extra matrices receive gradients; the base stays frozen.
3. A chat-format dataset is rendered through the model's chat template so
   the model learns exactly the token layout it will see at inference.
4. TRL's SFTTrainer runs supervised fine-tuning. The printed loss should go
   down over the run.
5. The adapters are written to `CONFIG.export.adapter_dir` for export.py.

Unsloth is imported lazily inside the functions that need it so that the
pure helpers (dataset rendering, loss reporting) can be tested on a CPU box
without the GPU stack installed.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Iterable

from config import CONFIG, PipelineConfig


# --------------------------------------------------------------------------
# Pure helpers (no GPU, no heavy imports) -- covered by tests/
# --------------------------------------------------------------------------
def render_chat(examples: dict[str, list], tokenizer: Any) -> dict[str, list[str]]:
    """Turn a batch of `messages` lists into flat training strings.

    `tokenizer.apply_chat_template(..., tokenize=False)` inserts the special
    role/turn tokens the model expects, so the fine-tuned model keeps working
    with the same template at serving time.
    """
    texts = [
        tokenizer.apply_chat_template(
            convo, tokenize=False, add_generation_prompt=False
        )
        for convo in examples["messages"]
    ]
    return {"text": texts}


def summarize_losses(log_history: Iterable[dict[str, Any]]) -> dict[str, float | None]:
    """Pick the first and last logged training loss out of a trainer log.

    Returns None values when no loss was logged (e.g. zero steps).
    """
    losses = [float(row["loss"]) for row in log_history if "loss" in row]
    if not losses:
        return {"first_loss": None, "last_loss": None, "steps": 0}
    return {"first_loss": losses[0], "last_loss": losses[-1], "steps": len(losses)}


# --------------------------------------------------------------------------
# GPU stages
# --------------------------------------------------------------------------
def load_base_model(cfg: PipelineConfig):
    """Step 3 of the workflow: load the base model with Unsloth."""
    from unsloth import FastLanguageModel  # patches transformers on import

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg.model.model_name,
        max_seq_length=cfg.model.max_seq_length,
        dtype=cfg.model.dtype,
        load_in_4bit=cfg.model.load_in_4bit,
        full_finetuning=False,
    )
    return model, tokenizer


def attach_lora(model, cfg: PipelineConfig):
    """Step 4: wrap the frozen base with trainable LoRA adapters."""
    from unsloth import FastLanguageModel

    return FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora.r,
        target_modules=list(cfg.lora.target_modules),
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        bias=cfg.lora.bias,
        use_gradient_checkpointing=cfg.lora.use_gradient_checkpointing,
        random_state=cfg.lora.random_state,
        use_rslora=False,
        loftq_config=None,
    )


def build_dataset(cfg: PipelineConfig, tokenizer):
    """Load the chat dataset and render every conversation to text."""
    from datasets import load_dataset
    from unsloth.chat_templates import standardize_sharegpt

    dataset = load_dataset(cfg.data.dataset_name, split=cfg.data.split)
    # Normalises {"from": "human", "value": ...} style rows into the
    # {"role": ..., "content": ...} layout chat templates expect. Rows that
    # are already in that layout pass through unchanged.
    dataset = standardize_sharegpt(dataset)
    return dataset.map(
        lambda batch: render_chat(batch, tokenizer),
        batched=True,
    )


def build_trainer(model, tokenizer, dataset, cfg: PipelineConfig):
    """Step 5: configure TRL's SFTTrainer with Unsloth-friendly settings."""
    from trl import SFTConfig, SFTTrainer

    args = SFTConfig(
        per_device_train_batch_size=cfg.train.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
        warmup_steps=cfg.train.warmup_steps,
        max_steps=cfg.train.max_steps,
        num_train_epochs=cfg.train.num_train_epochs,
        learning_rate=cfg.train.learning_rate,
        logging_steps=cfg.train.logging_steps,
        optim=cfg.train.optim,
        weight_decay=cfg.train.weight_decay,
        lr_scheduler_type=cfg.train.lr_scheduler_type,
        seed=cfg.train.seed,
        output_dir=cfg.train.output_dir,
        report_to=cfg.train.report_to,
        dataset_text_field=cfg.data.text_field,
    )
    return SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=args,
    )


def gpu_memory_report(label: str) -> None:
    """Print peak reserved memory so you can size the pod correctly."""
    try:
        import torch

        if not torch.cuda.is_available():
            return
        props = torch.cuda.get_device_properties(0)
        reserved_gb = torch.cuda.max_memory_reserved() / 1024**3
        total_gb = props.total_memory / 1024**3
        print(f"[{label}] {props.name}: {reserved_gb:.2f} / {total_gb:.2f} GB reserved")
    except Exception as exc:  # pragma: no cover - purely informational
        print(f"[{label}] memory report unavailable: {exc}")


def quick_generation_check(model, tokenizer, cfg: PipelineConfig) -> None:
    """Generate a few tokens so you can eyeball that the adapters behave."""
    from transformers import TextStreamer
    from unsloth import FastLanguageModel

    FastLanguageModel.for_inference(model)
    messages = [
        {
            "role": "system",
            "content": "reasoning language: French\n\nYou are a helpful assistant "
            "that can solve mathematical problems.",
        },
        {"role": "user", "content": "Solve x^5 + 3x^4 - 10 = 3."},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        reasoning_effort="low",
    ).to(model.device)
    _ = model.generate(
        **inputs, max_new_tokens=cfg.model.max_seq_length // 8,
        streamer=TextStreamer(tokenizer, skip_prompt=True),
    )


def main(cfg: PipelineConfig = CONFIG) -> int:
    print(f"Loading {cfg.model.model_name} (4-bit={cfg.model.load_in_4bit}) ...")
    model, tokenizer = load_base_model(cfg)
    gpu_memory_report("after load")

    print(f"Attaching LoRA r={cfg.lora.r}, alpha={cfg.lora.alpha} ...")
    model = attach_lora(model, cfg)

    print(f"Preparing dataset {cfg.data.dataset_name}[{cfg.data.split}] ...")
    dataset = build_dataset(cfg, tokenizer)
    print(f"  {len(dataset)} conversations")

    trainer = build_trainer(model, tokenizer, dataset, cfg)
    print("Training ...")
    stats = trainer.train()
    gpu_memory_report("after train")

    summary = summarize_losses(trainer.state.log_history)
    summary["train_runtime_s"] = float(stats.metrics.get("train_runtime", 0.0))
    print("Loss summary:", json.dumps(summary, indent=2))
    if summary["first_loss"] is not None and summary["last_loss"] is not None:
        direction = "down" if summary["last_loss"] < summary["first_loss"] else "NOT down"
        print(f"Loss went {direction}: {summary['first_loss']:.4f} -> {summary['last_loss']:.4f}")

    os.makedirs(cfg.export.adapter_dir, exist_ok=True)
    model.save_pretrained(cfg.export.adapter_dir)
    tokenizer.save_pretrained(cfg.export.adapter_dir)
    with open(os.path.join(cfg.export.adapter_dir, "train_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Adapters saved to {cfg.export.adapter_dir}/")

    if os.environ.get("SKIP_GENERATION_CHECK", "0") != "1":
        quick_generation_check(model, tokenizer, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())

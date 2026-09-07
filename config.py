"""Every knob for the fine-tune -> export -> serve -> invoke pipeline.

All stages read from this single module so that a change here (model name,
LoRA rank, output directories, server port) propagates everywhere.
Environment variables override the defaults where noted, which is handy on a
rented GPU pod where you may not want to edit files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class ModelConfig:
    # Unsloth ships pre-converted checkpoints that load faster and support
    # 4-bit loading out of the box.
    model_name: str = _env("MODEL_NAME", "unsloth/gpt-oss-20b")
    max_seq_length: int = int(_env("MAX_SEQ_LENGTH", "1024"))
    # Load the frozen base in 4-bit so a 20B model fits on a single 24 GB card
    # during training.
    load_in_4bit: bool = True
    # None lets Unsloth pick bf16 on Ampere+ and fp16 elsewhere.
    dtype: str | None = None


@dataclass(frozen=True)
class LoraConfig:
    r: int = int(_env("LORA_R", "8"))
    alpha: int = int(_env("LORA_ALPHA", "16"))
    dropout: float = 0.0
    bias: str = "none"
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    # "unsloth" enables Unsloth's memory-efficient gradient checkpointing,
    # which is what makes long-context training of a 20B model practical.
    use_gradient_checkpointing: str = "unsloth"
    random_state: int = 3407


@dataclass(frozen=True)
class DataConfig:
    # A small multilingual chain-of-thought dataset in chat ("messages")
    # format. Swap in any dataset whose rows carry a `messages` list.
    dataset_name: str = _env("DATASET_NAME", "HuggingFaceH4/Multilingual-Thinking")
    split: str = _env("DATASET_SPLIT", "train")
    text_field: str = "text"


@dataclass(frozen=True)
class TrainConfig:
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 5
    # Short demo run; set MAX_STEPS=-1 and NUM_EPOCHS to train on everything.
    max_steps: int = int(_env("MAX_STEPS", "30"))
    num_train_epochs: float = float(_env("NUM_EPOCHS", "1"))
    learning_rate: float = float(_env("LEARNING_RATE", "2e-4"))
    logging_steps: int = 1
    optim: str = "adamw_8bit"
    weight_decay: float = 0.01
    lr_scheduler_type: str = "linear"
    seed: int = 3407
    output_dir: str = _env("TRAIN_OUTPUT_DIR", "outputs")
    report_to: str = "none"


@dataclass(frozen=True)
class ExportConfig:
    # Where train.py stores the LoRA adapters (small, base model not included).
    adapter_dir: str = _env("ADAPTER_DIR", "lora_adapters")
    # Where export.py writes the merged, inference-ready checkpoint.
    merged_dir: str = _env("MERGED_DIR", "merged_16bit")
    # "merged_16bit" folds the adapters into a single bf16 checkpoint that any
    # inference engine can load. "mxfp4" keeps the base experts in MXFP4 and is
    # the choice when the serving GPU has < 48 GB of memory.
    save_method: str = _env("SAVE_METHOD", "merged_16bit")


@dataclass(frozen=True)
class ServeConfig:
    host: str = _env("SGLANG_HOST", "0.0.0.0")
    port: int = int(_env("SGLANG_PORT", "30002"))
    served_model_name: str = _env("SERVED_MODEL_NAME", "gpt-oss-20b-finetuned")

    @property
    def base_url(self) -> str:
        client_host = "localhost" if self.host == "0.0.0.0" else self.host
        return f"http://{client_host}:{self.port}/v1"


@dataclass(frozen=True)
class PipelineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    serve: ServeConfig = field(default_factory=ServeConfig)


CONFIG = PipelineConfig()

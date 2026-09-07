"""Stage 3: fold the LoRA adapters into the base model and write one checkpoint.

    python export.py                      # merged 16-bit (default)
    python export.py --method mxfp4       # keep MXFP4 experts, smaller on disk
    python export.py --adapters lora_adapters --out merged_16bit

Why merge at all? During training the adapters live next to the frozen base
as separate small matrices. Inference engines such as SGLang and vLLM want a
single self-contained model directory, so we combine base + adapters into
one artifact they can load directly.

`merged_16bit` produces a plain bf16 checkpoint (~40 GB for a 20B model), the
most portable format. `mxfp4` writes the MoE experts back in the 4-bit MXFP4
layout the base model shipped in (~13 GB), which is the option to pick when
the serving GPU has less than ~48 GB of memory.
"""

from __future__ import annotations

import argparse
import os
import sys

from config import CONFIG, PipelineConfig

VALID_METHODS = ("merged_16bit", "mxfp4", "lora")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--adapters", default=CONFIG.export.adapter_dir,
                        help="directory written by train.py")
    parser.add_argument("--out", default=CONFIG.export.merged_dir,
                        help="directory to write the exported checkpoint to")
    parser.add_argument("--method", default=CONFIG.export.save_method,
                        choices=VALID_METHODS,
                        help="merged_16bit (portable bf16), mxfp4 (compact), "
                             "or lora (adapters only)")
    return parser.parse_args(argv)


def export(adapter_dir: str, out_dir: str, method: str,
           cfg: PipelineConfig = CONFIG) -> str:
    """Load base + adapters through Unsloth and save with the chosen method."""
    if method not in VALID_METHODS:
        raise ValueError(f"unknown save method {method!r}; choose from {VALID_METHODS}")
    if not os.path.isdir(adapter_dir):
        raise FileNotFoundError(
            f"{adapter_dir!r} does not exist -- run train.py first"
        )

    from unsloth import FastLanguageModel

    # Loading the adapter directory re-attaches the LoRA weights on top of the
    # base model recorded in the adapter config.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter_dir,
        max_seq_length=cfg.model.max_seq_length,
        dtype=cfg.model.dtype,
        load_in_4bit=cfg.model.load_in_4bit,
    )
    model.save_pretrained_merged(out_dir, tokenizer, save_method=method)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print(f"Exporting {args.adapters} -> {args.out} using save_method={args.method} ...")
    out = export(args.adapters, args.out, args.method)
    size_gb = sum(
        os.path.getsize(os.path.join(root, f))
        for root, _, files in os.walk(out) for f in files
    ) / 1024**3
    print(f"Done: {out}/ ({size_gb:.1f} GB). Serve it with: bash serve.sh {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

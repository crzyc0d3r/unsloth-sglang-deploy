# unsloth-sglang-deploy

Take [gpt-oss-20B](https://github.com/openai/gpt-oss) from fine-tuning to a
live inference endpoint on one rented GPU: LoRA fine-tune it with
[Unsloth](https://github.com/unslothai/unsloth), export a merged checkpoint,
serve it with [SGLang](https://github.com/sgl-project/sglang) as an
OpenAI-compatible API, and call it with the standard `openai` client.

## What it does and why

Local experimentation only takes you so far. At some point a model has to
leave your laptop: it needs to be fine-tuned on proper compute, exported in a
format inference engines understand, and put behind an endpoint that can
handle real requests. This repo is that whole lifecycle as a handful of
small scripts, designed to run inside an on-demand GPU pod (the walkthrough
uses [RunPod](https://www.runpod.io/); any CUDA box works).

| Stage | Where it runs | What happens |
|---|---|---|
| 1. Launch a pod | RunPod console | Rent a GPU (RTX 4090 for training; A100/H100-class to serve the bf16 merge). Your laptop is just the UI. |
| 2. Open a terminal / Jupyter | inside the pod | Clone this repo, `bash pod_setup.sh --serve`. |
| 3. Load the model | `train.py` | Unsloth loads `unsloth/gpt-oss-20b` with 4-bit frozen weights, which is what makes a 20B model practical on a single card. |
| 4. Add LoRA adapters | `train.py` | Small trainable matrices on the attention and MLP projections; the 20B base stays frozen, so training is cheap and stable. |
| 5. Fine-tune | `train.py` | TRL `SFTTrainer` on a chat dataset rendered through the model's own chat template. Loss should fall over the run. |
| 6. Export | `export.py` | `save_pretrained_merged` folds base + adapters into one artifact (`merged_16bit` by default, `mxfp4` for small GPUs). |
| 7. Serve | `serve.sh` | `sglang.launch_server` loads the checkpoint and exposes `/v1` on port **30002**. |
| 8. Invoke | `client.py` | Plain `openai.OpenAI(base_url=...)`; no custom tooling because the API is OpenAI-compatible. |

## Architecture / data flow

```mermaid
flowchart LR
    subgraph POD["GPU pod (RunPod or any CUDA machine)"]
        direction LR
        B["unsloth/gpt-oss-20b<br/>frozen, 4-bit"] --> L["LoRA adapters<br/>q,k,v,o,gate,up,down"]
        D["chat dataset<br/>HuggingFaceH4/Multilingual-Thinking"] -->|"render_chat via<br/>chat template"| T
        L --> T["train.py<br/>SFTTrainer"]
        T -->|"save_pretrained"| A["lora_adapters/"]
        A --> E["export.py<br/>save_pretrained_merged"]
        E --> M["merged_16bit/<br/>(or mxfp4)"]
        M --> S["serve.sh<br/>python -m sglang.launch_server<br/>:30002/v1"]
    end
    C["client.py<br/>openai.OpenAI(base_url)"] <-->|"chat.completions"| S
```

## Code map

| File | Responsibility |
|---|---|
| `config.py` | Single source of truth for every knob: model id, sequence length, LoRA rank/alpha/targets, dataset, trainer hyper-parameters, export directories/method, server host/port/model name. Environment variables (`MODEL_NAME`, `MAX_STEPS`, `SGLANG_PORT`, ...) override defaults. |
| `pod_setup.sh` | One-time dependency install inside a fresh pod (`--serve` also installs SGLang) and a CUDA sanity print. |
| `train.py` | Stages 3-5. `load_base_model` → `attach_lora` → `build_dataset` (`standardize_sharegpt` + `render_chat`) → `build_trainer` → train → save adapters + `train_summary.json`. Ends with a short generation so you can eyeball the tuned model. Pure helpers (`render_chat`, `summarize_losses`) have no GPU dependency. |
| `export.py` | Stage 6. Re-attaches the adapters and writes a merged checkpoint with `--method merged_16bit` (portable bf16), `mxfp4` (compact) or `lora` (adapters only). |
| `serve.sh` | Stage 7. Launches SGLang with `--served-model-name`, port 30002, optional tensor parallelism (`TP_SIZE`). |
| `client.py` | Stage 8. Discovers the served model id from `/v1/models`, sends a chat completion (optionally streamed), prints the answer. Works against any OpenAI-compatible server. |
| `tests/test_pipeline.py` | CPU-only checks: chat rendering, loss summary, config invariants, export argument handling, and the client flow against an in-process mock of SGLang's `/v1/models` and `/v1/chat/completions` (plain + SSE streaming). |
| `requirements.txt` / `requirements-serve.txt` | Training/client deps vs. the SGLang serving stack (kept apart because SGLang pins its own CUDA kernels). |

How the pieces fit: `config.py` is imported by every script; `train.py`
produces `lora_adapters/`, which `export.py` turns into `merged_16bit/`, which
`serve.sh` loads; `client.py` only knows the server's URL.

## Run it

Inside the pod (steps 1-2 are just "rent a GPU and open a terminal"):

```bash
git clone <this repo> && cd unsloth-sglang-deploy
bash pod_setup.sh --serve          # installs requirements + SGLang, prints GPU info

python train.py                    # load -> LoRA -> SFT -> lora_adapters/
python export.py                   # lora_adapters/ -> merged_16bit/
bash serve.sh                      # OpenAI-compatible server on :30002 (keep it running)
```

In a second terminal (or from your laptop, with the pod's port 30002 exposed):

```bash
python client.py "Solve x^5 + 3x^4 - 10 = 3."
python client.py --stream "Explain LoRA in two sentences."
python client.py --base-url http://<pod-ip>:30002/v1 "hello"
```

Useful overrides:

```bash
MAX_STEPS=200 python train.py                    # longer run (default 30 demo steps)
DATASET_NAME=your/chat-dataset python train.py   # any dataset with a `messages` column
python export.py --method mxfp4                  # ~13 GB checkpoint instead of ~40 GB
TP_SIZE=2 bash serve.sh                          # split across two GPUs
SERVED_MODEL_NAME=my-model bash serve.sh         # id clients will see
```

Tests (no GPU needed):

```bash
pip install openai
python -m tests.test_pipeline      # or: pytest
```

## Hardware notes

- **Training**: with 4-bit base weights and Unsloth gradient checkpointing,
  gpt-oss-20B LoRA fits in roughly 14 GB of VRAM at `MAX_SEQ_LENGTH=1024`, so
  a 24 GB card (RTX 4090 / L4) is enough.
- **Serving**: `merged_16bit` is a ~40 GB bf16 checkpoint and wants a 48-80 GB
  GPU (A6000/A100/H100) or `TP_SIZE=2` across two 24 GB cards.
  `--method mxfp4` keeps the MoE experts in the 4-bit layout the base ships
  in (~13 GB) and serves comfortably on a single 24 GB GPU.
- SGLang prints `The server is fired up and ready to roll!` once it accepts
  requests; expose port 30002 in the pod's network settings to call it from
  outside.
- No API key is required by default. `client.py` sends the placeholder
  `EMPTY` (or `OPENAI_API_KEY` if set); start SGLang with `--api-key` if you
  want the endpoint protected.

## References

- Unsloth: https://github.com/unslothai/unsloth (gpt-oss fine-tuning notebooks and `save_pretrained_merged`)
- SGLang: https://github.com/sgl-project/sglang (OpenAI-compatible server, `sglang.launch_server`)
- gpt-oss: https://github.com/openai/gpt-oss and https://huggingface.co/unsloth/gpt-oss-20b
- Dataset: https://huggingface.co/datasets/HuggingFaceH4/Multilingual-Thinking
- TRL SFTTrainer: https://github.com/huggingface/trl
- RunPod: https://www.runpod.io/

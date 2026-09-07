#!/usr/bin/env bash
# One-time setup inside a fresh GPU pod (e.g. a RunPod PyTorch template).
#
#   bash pod_setup.sh          # training + client deps
#   bash pod_setup.sh --serve  # ...plus SGLang for serve.sh
#
# Assumes a CUDA-enabled PyTorch is already present (all RunPod PyTorch
# images ship one); pip will upgrade it only if the pins below require it.
set -euo pipefail

cd "$(dirname "$0")"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

if [ "${1:-}" = "--serve" ]; then
  python -m pip install -r requirements-serve.txt
fi

python - <<'EOF'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name} ({p.total_memory / 1024**3:.0f} GB)")
EOF
echo "Ready. Next: python train.py"

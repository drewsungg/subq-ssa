#!/usr/bin/env bash
# Environment guard for NVIDIA DGX Spark (GB10, sm_121) Triton & PyTorch bring-up.
# Usage: source scripts/env_spark.sh

export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-/usr/local/cuda/bin/ptxas}"
export TORCH_CUDA_ARCH_LIST="12.1+PTX"
unset TRITON_OVERRIDE_ARCH

echo "=== DGX Spark Environment ==="
echo "TRITON_PTXAS_PATH=$TRITON_PTXAS_PATH"
echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
fi
python3 - <<'PY'
import torch
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, "Avail:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0), "Cap:", torch.cuda.get_device_capability(0))
try:
    import triton
    print("Triton:", triton.__version__)
except Exception as exc:
    print("Triton import failed:", exc)
PY

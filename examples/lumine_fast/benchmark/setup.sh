#!/bin/bash
set -euo pipefail
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -m pip uninstall -y torchaudio torchvision
python -m pip install --no-cache-dir -q -r /content/Lumine/training/lfm3/requirements-vllm.txt transformers==5.22.1 datasets==5.2.0 huggingface_hub==2.4.0 einops aiohttp
python - <<'PY'
import torch,vllm
from vllm.model_executor.models import ModelRegistry
assert torch.cuda.is_available() and 'L4' in torch.cuda.get_device_name(0)
assert 'Lfm3VlForConditionalGeneration' in ModelRegistry.get_supported_archs()
print('SUPPORT_PASS',vllm.__version__,torch.__version__,torch.cuda.get_device_name(0),flush=True)
PY

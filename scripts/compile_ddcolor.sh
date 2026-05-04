#!/bin/bash
# =============================================================================
# DDColor-tiny colorization model → ONNX export for CPU inference
#
# This script exports DDColor-tiny to ONNX for use with onnxruntime on Pi 5.
# Note: DDColor-tiny at 256x256 does NOT compile to Hailo-10H HEF due to
# transformer attention layer memory limits. CPU inference via onnxruntime
# gives full quality at ~5 seconds per image on Raspberry Pi 5.
#
# Requires: Python 3.12, pip
#
# Usage:
#   ./scripts/compile_ddcolor.sh
#
# Output: ddcolor_build/ddcolor_tiny_256_simplified.onnx
# Copy this file to your Pi: ~/Hailo/hailo_tools/ddcolor_tiny_256_simplified.onnx
# =============================================================================

set -e

WORK_DIR="$(pwd)/ddcolor_build"
mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

echo "=== Step 1: Clone DDColor repo ==="
if [ ! -d "DDColor" ]; then
    git clone https://github.com/piddnad/DDColor.git
fi
cd DDColor

echo "=== Step 2: Create venv ==="
python3 -m venv /tmp/ddcolor_venv
source /tmp/ddcolor_venv/bin/activate

pip install --quiet torch==2.2.0+cpu torchvision==0.17.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu
pip install --quiet "numpy<2" onnx onnxsim timm einops setuptools

echo "=== Step 3: Download DDColor-tiny weights ==="
if [ ! -f "ddcolor_paper_tiny.pth" ]; then
    wget -q --show-progress \
        https://huggingface.co/piddnad/ddcolor-models/resolve/main/ddcolor_paper_tiny.pth
fi

echo "=== Step 4: Export to ONNX ==="
python3 - << 'PYEOF'
import sys, torch
sys.path.insert(0, '.')
from basicsr.archs.ddcolor_arch import DDColor

model = DDColor(
    encoder_name='convnext-t',
    decoder_name='MultiScaleColorDecoder',
    input_size=[256, 256],
    num_output_channels=2,
    last_norm='Spectral',
    do_normalize=False,
    num_queries=100,
    num_scales=3,
    dec_layers=9
).eval()

ckpt = torch.load('ddcolor_paper_tiny.pth', map_location='cpu')
model.load_state_dict(ckpt['params'], strict=False)
print("Weights loaded")

dummy = torch.zeros(1, 3, 256, 256)
traced = torch.jit.trace(model, dummy)
print("JIT trace OK")

torch.onnx.export(
    traced, dummy,
    "ddcolor_tiny_256.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=12
)
print("Exported: ddcolor_tiny_256.onnx")
PYEOF

echo "=== Step 5: Simplify ONNX ==="
python3 - << 'PYEOF'
import onnx
from onnxsim import simplify

model = onnx.load("ddcolor_tiny_256.onnx")
model_sim, ok = simplify(model)
onnx.save(model_sim, "ddcolor_tiny_256_simplified.onnx")
print("OK:", ok)
print("Input:", [d.dim_value for d in model_sim.graph.input[0].type.tensor_type.shape.dim])
print("Output:", [d.dim_value for d in model_sim.graph.output[0].type.tensor_type.shape.dim])
PYEOF

deactivate

echo ""
echo "=== Done ==="
echo "ONNX file: $(pwd)/ddcolor_tiny_256_simplified.onnx"
echo ""
echo "Copy to Pi:"
echo "  scp $(pwd)/ddcolor_tiny_256_simplified.onnx pi@<pi-ip>:~/Hailo/hailo_tools/"
echo ""
echo "Install onnxruntime on Pi:"
echo "  wget https://github.com/microsoft/onnxruntime/releases/download/v1.17.1/onnxruntime-linux-aarch64-1.17.1.tgz"
echo "  tar -xzf onnxruntime-linux-aarch64-1.17.1.tgz"
echo "  sudo cp -r onnxruntime-linux-aarch64-1.17.1/include/* /usr/local/include/"
echo "  sudo cp -r onnxruntime-linux-aarch64-1.17.1/lib/* /usr/local/lib/"
echo "  sudo ldconfig"

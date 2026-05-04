#!/bin/bash
# =============================================================================
# DDColor ECCV16 colorization model → HEF compilation script for Hailo-10H
#
# Requires:
#   - Hailo DFC 5.3.0 venv activated
#   - Python 3.12, pip
#
# Usage:
#   source /path/to/hailo_venv/bin/activate
#   ./scripts/compile_colorization.sh
#
# Output: colorization_build/colorization/colorization_eccv16.hef
# =============================================================================

set -e

WORK_DIR="$(pwd)/colorization_build"
mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

echo "=== Step 1: Clone Zhang colorization repo ==="
if [ ! -d "colorization" ]; then
    git clone https://github.com/richzhang/colorization.git
fi
cd colorization

echo "=== Step 2: Create ONNX export venv with torch 2.2.0 ==="
python3 -m venv /tmp/onnx_export_venv
source /tmp/onnx_export_venv/bin/activate

pip install --quiet torch==2.2.0+cpu torchvision==0.17.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu
pip install --quiet "numpy<2" onnx onnxsim opencv-python-headless

echo "=== Step 3: Download pretrained weights ==="
wget -q --show-progress \
    https://colorizers.s3.us-east-2.amazonaws.com/colorization_release_v2-9b330a0b.pth \
    -O colorization_release_v2-9b330a0b.pth

echo "=== Step 4: Export to ONNX ==="
python3 - << 'PYEOF'
import torch
import sys
sys.path.insert(0, '.')
from colorizers import eccv16

model = eccv16(pretrained=True).eval()
dummy = torch.zeros(1, 1, 256, 256)

torch.onnx.export(
    model, dummy,
    "colorization_eccv16.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=11
)
print("Exported: colorization_eccv16.onnx")
PYEOF

echo "=== Step 5: Simplify ONNX ==="
python3 - << 'PYEOF'
import onnx
from onnxsim import simplify

model = onnx.load("colorization_eccv16.onnx")
model_sim, ok = simplify(model)
onnx.save(model_sim, "colorization_eccv16_simplified.onnx")
print("Simplified OK:", ok)
print("Input:", [d.dim_value for d in model_sim.graph.input[0].type.tensor_type.shape.dim])
print("Output:", [d.dim_value for d in model_sim.graph.output[0].type.tensor_type.shape.dim])
PYEOF

deactivate  # leave onnx venv, return to hailo venv

echo "=== Step 6: Download CBSD68 calibration dataset ==="
if [ ! -d "CBSD68-dataset-master" ]; then
    wget -q --show-progress \
        https://github.com/clausmichele/CBSD68-dataset/archive/refs/heads/master.zip \
        -O cbsd68.zip
    unzip -q cbsd68.zip
    rm cbsd68.zip
fi

echo "=== Step 7: Create calibration .npy files ==="
python3 - << 'PYEOF'
import cv2
import numpy as np
import os

src_dir = "CBSD68-dataset-master/CBSD68/original_png"
dst_dir = "calib_npy"
os.makedirs(dst_dir, exist_ok=True)

for f in os.listdir(dst_dir):
    os.remove(os.path.join(dst_dir, f))

files = [f for f in os.listdir(src_dir) if f.endswith('.png')]
for fname in sorted(files):
    img = cv2.imread(os.path.join(src_dir, fname))
    img_float = img.astype(np.float32) / 255.0
    lab = cv2.cvtColor(img_float, cv2.COLOR_BGR2Lab)
    L = lab[:, :, 0]                    # L in [0, 100]
    L = cv2.resize(L, (256, 256))
    arr = L[:, :, np.newaxis]           # NHWC (256, 256, 1)
    np.save(os.path.join(dst_dir, fname.replace('.png', '.npy')), arr)

saved = os.listdir(dst_dir)
print(f"Saved {len(saved)} calibration files")
print("Shape:", np.load(os.path.join(dst_dir, saved[0])).shape)
PYEOF

echo "=== Step 8: Parse ONNX to HAR ==="
hailo parser onnx colorization_eccv16_simplified.onnx \
    --hw-arch hailo10h \
    --net-name colorization_eccv16

echo "=== Step 9: Optimize (quantize) HAR ==="
cat > colorization.alls << 'EOF'
performance_param(compiler_optimization_level=0)
model_optimization_flavor(optimization_level=0, compression_level=0)
EOF

hailo optimize colorization_eccv16.har \
    --hw-arch hailo10h \
    --calib-set-path calib_npy/ \
    --model-script colorization.alls \
    --output-har-path colorization_eccv16_optimized.har

echo "=== Step 10: Compile to HEF ==="
hailo compiler colorization_eccv16_optimized.har \
    --hw-arch hailo10h \
    --output-dir .

echo ""
echo "=== Done ==="
echo "HEF file: $(pwd)/colorization_eccv16.hef"
hailortcli parse-hef colorization_eccv16.hef

#!/bin/bash
# =============================================================================
# Hailo-10H Image Processor — Environment Setup
# Raspberry Pi 5 + Hailo AI HAT+ 2 (Hailo-10H)
#
# Run once after cloning the repo:
#   chmod +x env_setup.sh
#   ./env_setup.sh
#
# What this script does:
#   1. Checks HailoRT driver and device
#   2. Installs system packages (cmake, opencv, asio)
#   3. Installs Crow HTTP framework
#   4. Installs onnxruntime C++ (for DDColor CPU inference)
#   5. Downloads HEF model files from Hailo S3
#   6. Optionally generates DDColor ONNX (requires torch)
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORT_VERSION="1.17.1"
ORT_ARCH="aarch64"
ORT_URL="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-${ORT_ARCH}-${ORT_VERSION}.tgz"
HAILO_S3="https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.3.0/hailo10h"

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

ok()   { echo -e "${GREEN}[OK]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
fail() { echo -e "${RED}[FAIL]${NC} $1"; }
info() { echo -e "  --> $1"; }

echo "============================================================"
echo "  Hailo-10H Image Processor — Environment Setup"
echo "  Project dir: $SCRIPT_DIR"
echo "============================================================"
echo ""

# ── Step 1: Check Hailo device ────────────────────────────────────────────────
echo "--- Step 1: Checking Hailo-10H device ---"

if ! command -v hailortcli &>/dev/null; then
    fail "hailortcli not found — HailoRT 5.3.0 must be installed first"
    info "Install from: https://hailo.ai/developer-zone/"
    exit 1
fi

ok "HailoRT CLI found — version: $(hailortcli -v 2>/dev/null | grep -oP '\d+\.\d+\.\d+')"

ARCH=$(hailortcli fw-control identify 2>/dev/null | grep "Device Architecture" | awk '{print $NF}' || echo "unknown")
if [[ "$ARCH" == *"HAILO10H"* ]]; then
    ok "Device architecture: $ARCH"
elif [[ "$ARCH" == "unknown" ]]; then
    warn "Could not read device arch — skipping"
else
    warn "Expected HAILO10H, got: $ARCH — HEF files may not be compatible"
fi

echo ""

# ── Step 2: System packages ───────────────────────────────────────────────────
echo "--- Step 2: Installing system packages ---"

sudo apt-get update -qq
sudo apt-get install -y \
    cmake \
    build-essential \
    libopencv-dev \
    libasio-dev \
    pkg-config \
    wget \
    git \
    python3-pip
ok "System packages installed"

echo ""

# ── Step 3: Crow HTTP framework ───────────────────────────────────────────────
echo "--- Step 3: Installing Crow HTTP framework ---"

if [ -f "/opt/crow/include/crow.h" ]; then
    ok "Crow already installed at /opt/crow"
elif [ -f "/usr/local/include/crow.h" ] || [ -f "/usr/include/crow.h" ]; then
    ok "Crow already installed (system path)"
else
    info "Cloning Crow into /opt/crow..."
    sudo git clone --quiet https://github.com/CrowCpp/Crow.git /opt/crow
    ok "Crow installed at /opt/crow"
fi

echo ""

# ── Step 4: onnxruntime C++ ───────────────────────────────────────────────────
echo "--- Step 4: Installing onnxruntime C++ v${ORT_VERSION} ---"

if [ -f "/usr/local/lib/libonnxruntime.so" ]; then
    ok "onnxruntime already installed"
else
    info "Downloading onnxruntime ${ORT_VERSION} for ${ORT_ARCH}..."
    TMP_DIR=$(mktemp -d)
    wget -q --show-progress "$ORT_URL" -O "$TMP_DIR/onnxruntime.tgz"

    info "Extracting..."
    tar -xzf "$TMP_DIR/onnxruntime.tgz" -C "$TMP_DIR"
    ORT_DIR=$(find "$TMP_DIR" -maxdepth 1 -type d -name "onnxruntime-*" | head -1)

    info "Installing headers and libraries..."
    sudo cp -r "$ORT_DIR/include/"* /usr/local/include/
    sudo cp -r "$ORT_DIR/lib/"*     /usr/local/lib/
    sudo ldconfig

    rm -rf "$TMP_DIR"
    ok "onnxruntime installed"
fi

echo ""

# ── Step 5: Download HEF files ────────────────────────────────────────────────
echo "--- Step 5: Downloading HEF model files ---"

cd "$SCRIPT_DIR"

HEFS=(
    "real_esrgan_x2.hef"
    "dncnn_color_blind.hef"
    "dncnn3.hef"
    "zero_dce.hef"
)

for hef in "${HEFS[@]}"; do
    if [ -f "$hef" ]; then
        ok "$hef already exists ($(du -h "$hef" | cut -f1))"
    else
        info "Downloading $hef..."
        if wget -q --show-progress "${HAILO_S3}/${hef}" -O "$hef"; then
            ok "$hef downloaded ($(du -h "$hef" | cut -f1))"
        else
            fail "Failed to download $hef — check URL or network"
        fi
    fi
done

echo ""

# ── Step 6: DDColor ONNX ──────────────────────────────────────────────────────
echo "--- Step 6: DDColor ONNX model ---"

ONNX_FILE="$SCRIPT_DIR/ddcolor_tiny_256_simplified.onnx"

if [ -f "$ONNX_FILE" ]; then
    ok "ddcolor_tiny_256_simplified.onnx already exists ($(du -h "$ONNX_FILE" | cut -f1))"
else
    warn "ddcolor_tiny_256_simplified.onnx not found"
    echo ""
    echo "  DDColor requires an ONNX file generated from PyTorch weights."
    echo "  Options:"
    echo ""
    echo "  A) Generate on this Pi (takes ~20 min, needs ~2GB disk):"
    echo "     pip3 install torch onnx onnxsim onnxruntime timm einops --break-system-packages"
    echo "     ./scripts/compile_ddcolor.sh"
    echo "     cp ddcolor_build/DDColor/ddcolor_tiny_256_simplified.onnx ."
    echo ""
    echo "  B) Generate on a faster x86 Linux PC, then copy here:"
    echo "     scp ddcolor_tiny_256_simplified.onnx $(hostname):$SCRIPT_DIR/"
    echo ""
    echo "  The app will start without it — DDColor HD will simply not appear in the UI."
fi

echo ""

# ── Step 7: Build ─────────────────────────────────────────────────────────────
echo "--- Step 7: Building project ---"

cd "$SCRIPT_DIR"
mkdir -p build
cmake -B build -DCMAKE_BUILD_TYPE=Release -Wno-dev 2>&1 | tail -5
cmake --build build -j4

ok "Build complete: $SCRIPT_DIR/build/hailo_processor"

echo ""
echo "============================================================"
echo -e "${GREEN}  Setup complete!${NC}"
echo ""
echo "  Run the server:"
echo "    ./build/hailo_processor $SCRIPT_DIR 8080"
echo ""
echo "  Then open in browser:"
echo "    http://$(hostname -I | awk '{print $1}'):8080"
echo "============================================================"
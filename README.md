# Hailo-10H Image Processor

A local AI image processing web application for **Raspberry Pi 5 + Hailo AI HAT+ 2 (Hailo-10H)**. No cloud, no internet required — all inference runs on-device.

![Hailo-10H Image Processor UI](docs/screenshot.png)

## Features

| Model | Type | What it does |
|---|---|---|
| **Real-ESRGAN ×2** | Upscale | Perceptual 2× super-resolution — best for real photos, scans, JPEG artifacts |
| **DnCNN Color** | Enhance | Color photo denoising — removes grain from high-ISO or scanned photos |
| **DnCNN Grayscale** | Enhance | Grayscale photo denoising — processes luma channel via YCbCr |
| **Zero-DCE** | Enhance | Low-light enhancement — brightens dark/underexposed photos |
| **DDColor HD** | Colorize | AI colorization of black and white photos (CPU inference, ~5s) |

All Hailo models run on the Hailo-10H chip via HailoRT 5.3.0. DDColor uses ARM CPU via onnxruntime.

## Hardware Requirements

- Raspberry Pi 5
- Raspberry Pi AI HAT+ 2 (Hailo-10H chip — **not** Hailo-8L)
- HailoRT 5.3.0 driver (`h10-hailort-pcie-driver`)

## Quick Setup

Clone the repo and run the setup script — it handles everything automatically:

```bash
git clone https://github.com/yourusername/hailo-image-processor
cd hailo-image-processor

chmod +x env_setup.sh
./env_setup.sh
```

The setup script will:
- Verify `/dev/hailo0` and Hailo-10H arch
- Install system packages (cmake, opencv, asio)
- Install Crow HTTP framework into `/opt/crow`
- Install onnxruntime C++ 1.17.1 ARM64
- Download all 4 HEF model files from Hailo S3
- Build the project

## HEF Files

Downloaded automatically by `env_setup.sh`. Direct links for manual download:

```bash
wget "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.3.0/hailo10h/real_esrgan_x2.hef"
wget "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.3.0/hailo10h/dncnn_color_blind.hef"
wget "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.3.0/hailo10h/dncnn3.hef"
wget "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.3.0/hailo10h/zero_dce.hef"
```

All compiled for **Hailo-10H** architecture, HailoRT v5.3.0.

## DDColor ONNX Model

DDColor requires an ONNX file generated from PyTorch weights. Generate it on an x86 Linux PC:

```bash
./scripts/compile_ddcolor.sh
scp ddcolor_build/DDColor/ddcolor_tiny_256_simplified.onnx \
    pi@<pi-ip>:~/hailo_image_processor/
```

Or generate directly on the Pi (slower, ~20 min):

```bash
./scripts/compile_ddcolor.sh
cp ddcolor_build/DDColor/ddcolor_tiny_256_simplified.onnx .
```

The app works without it — DDColor HD simply won't appear in the UI.

## Run

```bash
./build/hailo_processor /path/to/hef/directory 8080
```

Open a browser on any device on the same network:

```
http://<raspberry-pi-ip>:8080
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| `argv[1]` | `.` | Directory containing HEF files and ONNX model |
| `argv[2]` | `8080` | HTTP port |
| `argv[3]` | `static` | Directory containing `index.html` |

### Example

```bash
# Run with all files in ~/hailo_image_processor
./build/hailo_processor ~/hailo_image_processor 8080
```

## Systemd Service (auto-start on boot)

```bash
sudo nano /etc/systemd/system/hailo-processor.service
```

```ini
[Unit]
Description=Hailo-10H Image Processor
After=network.target

[Service]
Type=simple
User=sergiit
WorkingDirectory=/home/sergiit/hailo_image_processor
ExecStart=/home/sergiit/hailo_image_processor/build/hailo_processor /home/sergiit/hailo_image_processor 8080
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable hailo-processor
sudo systemctl start hailo-processor
```

## Project Structure

```
hailo_image_processor/
├── CMakeLists.txt
├── README.md
├── env_setup.sh            # One-shot setup: packages, HEFs, build
├── src/
│   ├── iprocessor.hpp          # Common processor interface
│   ├── upscaler.hpp/.cpp       # Real-ESRGAN — tiled RGB inference
│   ├── dncnn_processor.hpp/.cpp  # DnCNN — color/grayscale denoising
│   ├── zero_dce_processor.hpp/.cpp  # Zero-DCE — low light enhancement
│   ├── ddcolor_cpu_processor.hpp/.cpp  # DDColor — CPU colorization
│   └── main.cpp                # Crow HTTP server + model registry
├── static/
│   └── index.html              # Web UI
├── scripts/
│   ├── compile_colorization.sh # Zhang ECCV16 → HEF (optional)
│   └── compile_ddcolor.sh      # DDColor → ONNX
├── uploads/                    # Auto-created at runtime
└── outputs/                    # Auto-created at runtime
```

## Architecture

```
Browser ←── HTTP ──→ C++ Crow server (port 8080)
                          │
                    ┌─────┴──────────────────┐
                    │  Hailo-10H (PCIe)       │
                    │  /dev/hailo0            │
                    │  Shared VDevice         │
                    │  ├── Real-ESRGAN x2     │
                    │  ├── DnCNN Color        │
                    │  ├── DnCNN Grayscale    │
                    │  └── Zero-DCE           │
                    └─────────────────────────┘
                          │
                    ┌─────┴──────────────────┐
                    │  ARM CPU               │
                    │  onnxruntime           │
                    │  └── DDColor HD        │
                    └─────────────────────────┘
```

**Key design decisions:**

- **Single shared VDevice** — all Hailo models share one VDevice instance. Creating multiple VDevices causes `HAILO_OUT_OF_PHYSICAL_DEVICES` error.
- **One job at a time** — HTTP 429 if a second upload arrives while a job is running.
- **Tiled inference** — all models use cosine-blended tiling for arbitrary image sizes. ESRGAN uses 32px overlap, DnCNN/Zero-DCE use tile_size/8 overlap.
- **DDColor on CPU** — DDColor-tiny transformer architecture exceeds Hailo-10H context memory at any input size > 128×128. CPU inference at 256×256 gives full quality.

## Performance

Tested on Raspberry Pi 5 + Hailo-10H:

| Model | 1080p input | Tiles |
|---|---|---|
| Real-ESRGAN ×2 | ~25s | ~15 |
| DnCNN Color | ~8s | ~6 |
| Zero-DCE | ~5s | ~8 |
| DDColor HD | ~5s | 1 (CPU) |

## License

MIT
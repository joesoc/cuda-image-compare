# CUDA Image Comparison

A collection of CUDA kernels and Python tools for GPU-accelerated image similarity comparison. The project includes four progressively optimized CUDA MSE (Mean Squared Error) kernels, a FastAPI service wrapping the best kernel, and a CLIP-based semantic comparison alternative.

## Project Structure

```
.
├── kernels/                  # CUDA source files
│   ├── image_compare_v1.cu   # Baseline: naive atomicAdd MSE kernel
│   ├── image_compare_v2.cu   # v2: per-block shared-memory reduction
│   ├── image_compare_v3.cu   # v3: two-pass reduction (multi-kernel)
│   ├── image_compare_v4.cu   # v4: optimized reduction + image auto-resize
│   └── vector_add.cu         # Introductory vector addition example
├── include/                  # Header-only third-party libraries
│   ├── stb_image.h           # Image loading (stb)
│   └── stb_image_resize.h    # Image resizing (stb)
├── api/
│   └── main.py               # FastAPI server exposing /compare endpoint
├── client/
│   ├── compare_images.py     # Python client for the FastAPI MSE service
│   └── clip_compare.py       # CLIP-based semantic similarity (PyTorch)
├── samples/
│   ├── image1.jpg
│   └── image2.png
└── .gitignore
```

## Kernel Progression

| Version | Technique | Notes |
|---------|-----------|-------|
| v1 | `atomicAdd` global accumulation | Simple but slow due to contention |
| v2 | Shared-memory per-block reduction | Single kernel, much faster |
| v3 | Two-pass multi-kernel reduction | Separates block & final summation |
| v4 | Optimized reduction + auto-resize | Production version; handles different image sizes |

## Requirements

### CUDA Kernels
- NVIDIA GPU with CUDA support
- CUDA Toolkit ≥ 12.0 (`nvcc`)

### FastAPI Server (`api/main.py`)
```
pip install fastapi uvicorn pynvml
```

### Python Clients
```
pip install requests                          # compare_images.py
pip install torch transformers pillow        # clip_compare.py
```

## Building the CUDA Kernels

All kernels are compiled from the `kernels/` directory. The `include/` directory is referenced via relative path (`../include/`), so compile from the repo root or pass `-I include` explicitly.

```bash
# v1 – baseline
nvcc kernels/image_compare_v1.cu -o image_compare_v1

# v2
nvcc kernels/image_compare_v2.cu -o image_compare_v2

# v3
nvcc kernels/image_compare_v3.cu -o image_compare_v3

# v4 (production – required by the FastAPI server)
nvcc kernels/image_compare_v4.cu -o image_compare_v4

# Vector addition example
nvcc kernels/vector_add.cu -o vector_add
```

## Usage

### Run a kernel directly

```bash
./image_compare_v4 samples/image1.jpg samples/image2.png
```

Output includes pixel-level MSE, PSNR, and GPU/CPU timing.

### Start the FastAPI server

The server expects the compiled `image_compare_v4` binary in the repo root.

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Endpoints:
- `GET  /health` – liveness check
- `GET  /gpu-specs` – GPU memory and name
- `POST /compare` – upload two images, returns MSE result

### Use the Python MSE client

```bash
python client/compare_images.py samples/image1.jpg samples/image2.png
```

By default targets `http://localhost:8000/compare`. Override with a third argument:

```bash
python client/compare_images.py img1.jpg img2.jpg http://myserver:8000/compare
```

### Use the CLIP semantic comparison

```bash
python client/clip_compare.py samples/image1.jpg samples/image2.png
```

Uses `openai/clip-vit-large-patch14` via HuggingFace. Returns a cosine similarity score (-1 to 1) with GPU inference timing.


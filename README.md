# CUDA Image Comparison

A collection of CUDA kernels and Python tools for GPU-accelerated image similarity comparison. The project includes four progressively optimized CUDA MSE (Mean Squared Error) kernels, a FastAPI service wrapping the best kernel, and a CLIP-based semantic comparison alternative.

## Documentation

| Document | Description |
|----------|-------------|
| [docs/api-reference.md](docs/api-reference.md) | Full REST API reference with request/response examples |
| [docs/openapi.yaml](docs/openapi.yaml) | OpenAPI 3.1 spec — import into Swagger UI, Postman, or Insomnia |
| [docs/configuration.md](docs/configuration.md) | `config.json` and environment variable reference |

The interactive Swagger UI is also served live at `http://localhost:8000/docs` when the server is running.

---

## Project Structure

```
.
├── kernels/                    # CUDA source files
│   ├── image_compare_v1.cu     # Baseline: naive atomicAdd MSE kernel
│   ├── image_compare_v2.cu     # v2: per-block shared-memory reduction
│   ├── image_compare_v3.cu     # v3: two-pass reduction (multi-kernel)
│   ├── image_compare_v4.cu     # v4: optimized reduction + image auto-resize
│   └── vector_add.cu           # Introductory vector addition example
├── include/                    # Header-only third-party libraries
│   ├── stb_image.h             # Image loading (stb)
│   └── stb_image_resize.h      # Image resizing (stb)
├── api/
│   ├── main.py                 # FastAPI server
│   ├── queue_manager.py        # Job queue, semaphore, persistence, perf counters
│   ├── config.json             # Runtime configuration (max_concurrent_threads)
│   └── logs/                   # Written at runtime (git-ignored)
│       ├── jobs.jsonl          # Append-only log of every finished job
│       ├── perf_counters.jsonl # Append-only log of thread-exhaustion events
│       └── perf_summary.json   # Rolling performance counter snapshot
├── client/
│   ├── compare_images.py       # Python client for the FastAPI MSE service
│   └── clip_compare.py         # CLIP-based semantic similarity (PyTorch)
├── docs/
│   ├── openapi.yaml            # OpenAPI 3.1 specification
│   ├── api-reference.md        # Human-readable API reference
│   └── configuration.md        # Configuration reference
├── samples/
│   ├── image1.jpg
│   └── image2.png
└── .gitignore
```

---

## Kernel Progression

| Version | Technique | Notes |
|---------|-----------|-------|
| v1 | `atomicAdd` global accumulation | Simple but slow due to contention |
| v2 | Shared-memory per-block reduction | Single kernel, much faster |
| v3 | Two-pass multi-kernel reduction | Separates block & final summation |
| v4 | Optimized reduction + auto-resize | Production version; used by the API |

---

## Requirements

### CUDA Kernels
- NVIDIA GPU with CUDA support
- CUDA Toolkit ≥ 12.0 (`nvcc`)

### FastAPI Server
```bash
pip install fastapi uvicorn pynvml
```

### Python Clients
```bash
pip install requests                       # compare_images.py
pip install torch transformers pillow      # clip_compare.py
```

---

## Building the CUDA Kernels

Compile from the repo root. The `include/` headers are resolved via relative
path inside each `.cu` file.

```bash
# v4 — production build required by the API server
nvcc kernels/image_compare_v4.cu -o image_compare_v4

# Earlier versions (optional)
nvcc kernels/image_compare_v1.cu -o image_compare_v1
nvcc kernels/image_compare_v2.cu -o image_compare_v2
nvcc kernels/image_compare_v3.cu -o image_compare_v3

# Vector addition example
nvcc kernels/vector_add.cu -o vector_add
```

---

## Usage

### Run a kernel directly

```bash
./image_compare_v4 samples/image1.jpg samples/image2.png
```

Output includes MSE, CPU/GPU timing, and a speedup ratio.

### Start the API server

The server expects the compiled `image_compare_v4` binary in the repo root.

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Browse to `http://localhost:8000/docs` for the interactive Swagger UI.

### Configure concurrency

Edit `api/config.json` before starting the server:

```json
{
  "max_concurrent_threads": 2
}
```

Or use an environment variable (takes precedence over the file):

```bash
MAX_CONCURRENT_THREADS=4 uvicorn api.main:app --host 0.0.0.0 --port 8000
```

See [docs/configuration.md](docs/configuration.md) for full details.

### API endpoints at a glance

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness check |
| `GET` | `/gpu-specs` | GPU hardware info |
| `POST` | `/compare` | Submit comparison job (blocks until complete) |
| `GET` | `/queue/status` | Live thread/queue snapshot |
| `GET` | `/queue/stats` | Aggregate timing statistics |
| `GET` | `/queue/jobs` | List all in-memory jobs |
| `GET` | `/queue/jobs/{id}` | Single job by UUID |
| `GET` | `/queue/log` | Persisted job log (survives restarts) |
| `GET` | `/queue/perf` | Thread-exhaustion counters |
| `GET` | `/queue/perf/log` | Thread-exhaustion event history |

Full request/response schemas: [docs/api-reference.md](docs/api-reference.md)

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

Uses `openai/clip-vit-large-patch14` via HuggingFace. Returns a cosine similarity score (−1 to 1) with GPU inference timing.


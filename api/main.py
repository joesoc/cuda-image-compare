from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import asyncio
import subprocess
import tempfile
import os
import json
from pathlib import Path
import pynvml
from typing import Dict

app = FastAPI(title="Image MSE Comparison API")

# Path to your compiled CUDA binary (built from kernels/image_compare_v4.cu)
EXECUTABLE = str(Path(__file__).parent.parent / "image_compare_v4")

# Initialize pynvml (GPU info)
pynvml.nvmlInit()

@app.get("/health")
async def health() -> Dict:
    return {"status": "healthy", "gpu_available": True}

@app.get("/gpu-specs")
async def get_gpu_specs() -> Dict:
    try:
        device_count = pynvml.nvmlDeviceGetCount()
        gpus = []
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            
            # 🔥 Fixed: handle both old (bytes) and new (str) versions
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            
            gpus.append({
                "id": i,
                "name": name,
                "memory_total_mb": memory.total // (1024 * 1024),
                "memory_free_mb": memory.free // (1024 * 1024),
            })
        return {"gpu_count": device_count, "gpus": gpus}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to query GPU: {str(e)}")
@app.post("/compare")
async def compare_images(
    image1: UploadFile = File(..., description="First image"),
    image2: UploadFile = File(..., description="Second image")
):
    # Basic validation
    if not image1.content_type or not image1.content_type.startswith("image/"):
        raise HTTPException(400, "image1 must be an image file")
    if not image2.content_type or not image2.content_type.startswith("image/"):
        raise HTTPException(400, "image2 must be an image file")

    # Optional: limit file size (20 MB)
    MAX_SIZE = 20 * 1024 * 1024
    content1 = await image1.read()
    content2 = await image2.read()
    if len(content1) > MAX_SIZE or len(content2) > MAX_SIZE:
        raise HTTPException(400, "Each image must be < 20 MB")

    # Save to temporary files and run CUDA binary
    with tempfile.TemporaryDirectory() as tmp:
        path1 = os.path.join(tmp, f"img1_{image1.filename or 'img1'}")
        path2 = os.path.join(tmp, f"img2_{image2.filename or 'img2'}")
        
        Path(path1).write_bytes(content1)
        Path(path2).write_bytes(content2)

        try:
            # Run in thread so we don't block the event loop
            result = await asyncio.to_thread(
                subprocess.run,
                [EXECUTABLE, path1, path2],
                capture_output=True,
                text=True,
                timeout=60,
                check=True
            )

            # Extract JSON part
            output = result.stdout
            start = output.find("===JSON_RESULT_BEGIN===")
            end = output.find("===JSON_RESULT_END===")

            if start == -1 or end == -1:
                return JSONResponse(
                    status_code=500,
                    content={"error": "Could not parse result from CUDA program", "raw": output}
                )

            json_str = output[start + len("===JSON_RESULT_BEGIN===\n"):end].strip()
            data = json.loads(json_str)
            return data

        except subprocess.CalledProcessError as e:
            raise HTTPException(500, f"CUDA program failed: {e.stderr}")
        except subprocess.TimeoutExpired:
            raise HTTPException(504, "Image comparison timed out")
        except json.JSONDecodeError:
            raise HTTPException(500, "Failed to parse JSON from CUDA binary")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
import torch
import os
import time
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import sys
from pathlib import Path

# Disable XET globally (fixes the download corruption)
os.environ["HF_HUB_DISABLE_XET"] = "1"

device = "cuda" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if device == "cuda" else torch.float32

print("🚀 Loading CLIP model (openai/clip-vit-large-patch14)...")
start_load = time.perf_counter()

model = CLIPModel.from_pretrained(
    "openai/clip-vit-large-patch14",
    torch_dtype=torch_dtype,
    trust_remote_code=True
).to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

load_time_ms = (time.perf_counter() - start_load) * 1000

print(f"✅ Model loaded in {load_time_ms:.1f} ms")
print(f"   GPU Memory used: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")
print(f"   Peak GPU Memory: {torch.cuda.max_memory_allocated() / 1024**2:.1f} MB\n")

def compare_images_clip(image1_path: str, image2_path: str):
    print(f"🔄 Comparing: {Path(image1_path).name} + {Path(image2_path).name}")
    
    # === TIMING START ===
    total_start = time.perf_counter()
    
    # 1. Image loading + preprocessing
    prep_start = time.perf_counter()
    img1 = Image.open(image1_path).convert("RGB")
    img2 = Image.open(image2_path).convert("RGB")
    
    inputs1 = processor(images=img1, return_tensors="pt").to(device)
    inputs2 = processor(images=img2, return_tensors="pt").to(device)
    prep_time_ms = (time.perf_counter() - prep_start) * 1000
    
    # 2. GPU Inference
    inf_start = time.perf_counter()
    with torch.no_grad():
        vision_outputs1 = model.vision_model(inputs1.pixel_values)
        vision_outputs2 = model.vision_model(inputs2.pixel_values)
        
        img1_feat = model.visual_projection(vision_outputs1.pooler_output)[0]
        img2_feat = model.visual_projection(vision_outputs2.pooler_output)[0]
    
    # Normalize and compute similarity
    img1_feat = img1_feat / img1_feat.norm(p=2, dim=-1, keepdim=True)
    img2_feat = img2_feat / img2_feat.norm(p=2, dim=-1, keepdim=True)
    similarity = (img1_feat * img2_feat).sum().item()
    
    inf_time_ms = (time.perf_counter() - inf_start) * 1000
    total_time_ms = (time.perf_counter() - total_start) * 1000
    # === TIMING END ===
    
    # Results
    print(f"✅ CLIP Similarity: {similarity:.4f} (range -1.0 to 1.0)")
    print(f"   → {similarity*100:.1f}% similar")
    
    if similarity > 0.85:
        print("   🎉 Almost identical (same scene/content)")
    elif similarity > 0.70:
        print("   👍 Very similar")
    elif similarity > 0.50:
        print("   ⚠️  Moderately similar")
    else:
        print("   ❌ Quite different")
    
    # === PERFORMANCE SUMMARY ===
    print("\n📊 PERFORMANCE:")
    print(f"   Preprocessing : {prep_time_ms:6.1f} ms")
    print(f"   Inference     : {inf_time_ms:6.1f} ms")
    print(f"   Total time    : {total_time_ms:6.1f} ms")
    print(f"   GPU Memory    : {torch.cuda.memory_allocated() / 1024**2:.1f} MB")
    
    return similarity

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python clip_compare.py image1.jpg image2.png")
        sys.exit(1)
    
    compare_images_clip(sys.argv[1], sys.argv[2])
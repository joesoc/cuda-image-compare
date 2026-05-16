import requests
import sys
from pathlib import Path
import json

def compare_images(
    image1_path: str,
    image2_path: str,
    api_url: str = "http://llms.idoldemos.net:8000/compare"
):
    """
    Send two images to the FastAPI /compare endpoint and return the MSE result.
    
    Returns the parsed JSON on success, or raises an exception on failure.
    """
    # Basic file existence check
    if not Path(image1_path).exists():
        raise FileNotFoundError(f"Image 1 not found: {image1_path}")
    if not Path(image2_path).exists():
        raise FileNotFoundError(f"Image 2 not found: {image2_path}")

    # Open files in binary mode (required for multipart upload)
    with open(image1_path, "rb") as f1, open(image2_path, "rb") as f2:
        files = {
            "image1": (Path(image1_path).name, f1, "image/jpeg"),   # you can change MIME type if needed
            "image2": (Path(image2_path).name, f2, "image/jpeg")
        }

        print(f"🚀 Sending {Path(image1_path).name} + {Path(image2_path).name} to {api_url}...")

        response = requests.post(
            api_url,
            files=files,
            timeout=120   # give the GPU time to process large images
        )

    # Handle HTTP errors
    if response.status_code != 200:
        try:
            error_detail = response.json().get("detail", response.text)
        except:
            error_detail = response.text
        raise Exception(f"❌ API error {response.status_code}: {error_detail}")

    # Parse and return the result
    result = response.json()
    print("✅ Success!")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage:")
        print("  python compare_client.py <image1_path> <image2_path>")
        print("\nExample:")
        print("  python compare_client.py photo1.jpg photo2.png")
        sys.exit(1)

    try:
        compare_images(sys.argv[1], sys.argv[2])
    except Exception as e:
        print(f"💥 Error: {e}")
        sys.exit(1)
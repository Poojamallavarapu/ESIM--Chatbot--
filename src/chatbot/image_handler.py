import os
import json
import base64
import io
import time
from typing import Dict, Any
from PIL import Image

MAX_IMAGE_BYTES = int(10*1024 * 1024)  # Accept up to 10MB

from .ollama_runner import run_ollama_vision

# === IMPORT PADDLE OCR ===
try:
    from paddleocr import PaddleOCR
    import logging
    logging.getLogger("ppocr").setLevel(logging.ERROR)

    ocr_engine = PaddleOCR(
        use_angle_cls=False,
        lang='en',
        use_gpu=False,
        enable_mkldnn=False,
        use_mp=False,
        show_log=False
    )
    HAS_PADDLE = True
    print("[INIT] PaddleOCR initialized (Safe Mode).")
except Exception as e:
    HAS_PADDLE = False
    print(f"[INIT] PaddleOCR init failed: {e}")
    print("[INIT] Vision analysis unavailable. Text and netlist analysis still work.")


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def optimize_image_for_vision(image_path: str) -> bytes:
    try:
        img = Image.open(image_path)
        if img.mode not in ('RGB', 'L'):
            img = img.convert('RGB')

        max_width = 640
        max_height = 640

        if img.width > max_width or img.height > max_height:
            scale = min(max_width / img.width, max_height / img.height)
            new_size = (int(img.width * scale), int(img.height * scale))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
            print(f"[IMAGE] Resized to {new_size[0]}x{new_size[1]}")

        buffer = io.BytesIO()
        img.save(buffer, format='PNG', optimize=True, quality=85)
        return buffer.getvalue()

    except Exception as e:
        print(f"[IMAGE] Optimization failed: {e}, using original")
        with open(image_path, 'rb') as f:
            return f.read()


def extract_text_with_paddle(image_path: str) -> str:
    if not HAS_PADDLE:
        return ""
    try:
        result = ocr_engine.ocr(image_path, cls=True)
        detected_texts = []
        if result and result[0]:
            for line in result[0]:
                text = line[1][0]
                conf = line[1][1]
                if conf > 0.6:
                    detected_texts.append(text)
        return " ".join(detected_texts)
    except Exception as e:
        print(f"[OCR] PaddleOCR Failed: {e}")
        return ""


def _safe_components_list(components) -> list:
    """Convert components to a flat list of strings safely."""
    result = []
    seen = set()
    for comp in components:
        if isinstance(comp, dict):
            # Extract name/id from dict if possible
            name = comp.get("name") or comp.get("id") or comp.get("label") or str(comp)
            if name not in seen:
                seen.add(name)
                result.append(name)
        elif isinstance(comp, str) and comp not in seen:
            seen.add(comp)
            result.append(comp)
    return result


def analyze_and_extract(image_path: str) -> Dict[str, Any]:
    if not os.path.exists(image_path):
        return {
            "error": "Image file not found",
            "vision_summary": "",
            "component_counts": {},
            "circuit_analysis": {"circuit_type": "Unknown", "design_errors": [], "design_warnings": []},
            "components": [],
            "values": {}
        }

    try:
        file_size = os.path.getsize(image_path)
    except OSError as e:
        return {
            "error": f"Could not read image size: {e}",
            "vision_summary": "",
            "component_counts": {},
            "circuit_analysis": {"circuit_type": "Unknown", "design_errors": [], "design_warnings": []},
            "components": [],
            "values": {}
        }

    if file_size > MAX_IMAGE_BYTES:
        size_mb = round(file_size / (1024 * 1024), 2)
        return {
            "error": f"Image too large ({size_mb} MB). Max allowed size is 10 MB.",
            "vision_summary": "",
            "component_counts": {},
            "circuit_analysis": {"circuit_type": "Unknown", "design_errors": ["Image file size exceeded 10 MB limit"], "design_warnings": []},
            "components": [],
            "values": {}
        }

    print(f"[VISION] Processing image: {os.path.basename(image_path)}")
    image_bytes = optimize_image_for_vision(image_path)

    ocr_text = extract_text_with_paddle(image_path)
    clean_ocr = ocr_text.strip() if ocr_text else "No readable text detected."
    if ocr_text:
        print(f"[VISION] PaddleOCR Hints injected: {clean_ocr[:100]}...")

    prompt = f"""
ANALYZE THIS ELECTRONICS SCHEMATIC IMAGE.

CONTEXT FROM OCR SCAN (Text detected in image):
"{clean_ocr}"

INSTRUCTIONS:
1. Use the OCR text to identify component labels (e.g., D1=Diode, R1=Resistor).
2. Look for rotated text labels near symbols.
3. Identify the circuit topology.

VERY IMPORTANT:
1. DO NOT OVERCALCULATE component counts.
2. If a value is missing for a component, use "?".
3. Return ONLY valid JSON. No extra text.

RESPOND WITH JSON ONLY.
"""

    max_retries = 2
    for attempt in range(max_retries):
        try:
            print(f"[VISION] Attempt {attempt + 1}/{max_retries}...")
            response_text = run_ollama_vision(prompt, image_bytes)

            cleaned_json = response_text.replace("```json", "").replace("```", "").strip()
            if "{" in cleaned_json and "}" in cleaned_json:
                start = cleaned_json.index("{")
                end = cleaned_json.rindex("}") + 1
                cleaned_json = cleaned_json[start:end]

            data = json.loads(cleaned_json)

            required_keys = ["vision_summary", "component_counts", "circuit_analysis", "components", "values"]
            for key in required_keys:
                if key not in data:
                    raise ValueError(f"Missing required key: {key}")

            if not isinstance(data.get("circuit_analysis"), dict):
                data["circuit_analysis"] = {"circuit_type": "Unknown", "design_errors": [], "design_warnings": []}

            if "design_errors" not in data["circuit_analysis"]:
                data["circuit_analysis"]["design_errors"] = []

            if not data.get("component_counts") or all(v == 0 for v in data.get("component_counts", {}).values()):
                counts = {"R": 0, "C": 0, "U": 0, "Q": 0, "D": 0, "L": 0, "Misc": 0}
                for comp in data.get("components", []):
                    if isinstance(comp, str) and len(comp) > 0:
                        comp_type = comp[0].upper()
                        if comp_type in counts:
                            counts[comp_type] += 1
                data["component_counts"] = counts

            # Safe deduplication - handles both strings and dicts
            if data.get("components"):
                data["components"] = _safe_components_list(data["components"])

            print(f"[VISION] Success: {data.get('circuit_analysis', {}).get('circuit_type', 'Unknown')}")
            return data

        except Exception as e:
            print(f"[VISION] Attempt {attempt + 1} failed: {str(e)}")
            if attempt == max_retries - 1:
                return {
                    "error": f"Vision analysis failed: {str(e)}",
                    "vision_summary": "Unable to analyze circuit image",
                    "component_counts": {},
                    "circuit_analysis": {"circuit_type": "Unknown", "design_errors": ["Analysis failed"], "design_warnings": []},
                    "components": [],
                    "values": {}
                }
            else:
                time.sleep(2)


def analyze_image(image_path: str, question: str | None = None, preprocess: bool = True) -> str:
    """Helper for manual testing."""
    return str(analyze_and_extract(image_path))
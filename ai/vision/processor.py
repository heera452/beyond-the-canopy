"""Image validation, OpenCV feature extraction, and visual descriptor generation."""
from __future__ import annotations

import base64
import math
from typing import Any, Dict, List

import numpy as np
from PIL import Image


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else round(f, 4)
    except Exception:
        return default


def load_and_extract_image(file_path: str) -> Dict[str, Any]:
    """Validate image, extract dimensions, OpenCV quality metrics, color/edge descriptors,
    and generate an optional edge-saliency region preview.
    """
    with Image.open(file_path) as img:
        img_rgb = img.convert("RGB")
        width, height = img_rgb.size
        img_format = img.format or "UNKNOWN"
        mode = img.mode
        rgb_array = np.array(img_rgb)

    aspect_ratio = _safe_float(width / max(height, 1))

    # OpenCV metrics (gracefully fall back to numpy if cv2 missing)
    saliency_b64 = None
    region_box = None
    try:
        import cv2

        bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # Sharpness via variance of Laplacian
        laplacian_var = _safe_float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = _safe_float(np.mean(gray))
        contrast = _safe_float(np.std(gray))

        # Edge density via Canny
        edges = cv2.Canny(gray, 80, 180)
        edge_density = _safe_float(np.count_nonzero(edges) / max(edges.size, 1))

        # Colorfulness proxy (HSV saturation mean)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        saturation_mean = _safe_float(np.mean(hsv[:, :, 1]) / 255.0)
        hue_hist = cv2.calcHist([hsv], [0], None, [12], [0, 180]).flatten()
        hue_hist = (hue_hist / (hue_hist.sum() + 1e-8)).tolist()

        # Green canopy index (rough ecological vegetation cue)
        r_f = rgb_array[:, :, 0].astype(np.float32)
        g_f = rgb_array[:, :, 1].astype(np.float32)
        b_f = rgb_array[:, :, 2].astype(np.float32)
        exg = (2.0 * g_f - r_f - b_f) / 255.0
        vegetation_index = _safe_float(np.mean(exg > 0.08))

        # Generate visual attention / edge-density region preview (transparently labeled as edge saliency, NOT object detection)
        blurred = cv2.GaussianBlur(edges.astype(np.float32), (31, 31), 0)
        norm = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, thresh = cv2.threshold(norm, 120, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > (width * height * 0.01):
                x, y_box, w_box, h_box = cv2.boundingRect(largest)
                region_box = {
                    "x": int(x),
                    "y": int(y_box),
                    "width": int(w_box),
                    "height": int(h_box),
                    "area_ratio": _safe_float((w_box * h_box) / max(width * height, 1)),
                    "method": "OpenCV Edge-Density Saliency Region (Not Species Bounding Box)",
                }

        # Render compact overlay preview (max 640px wide)
        scale = min(1.0, 640.0 / max(width, 1))
        disp_w = max(1, int(width * scale))
        disp_h = max(1, int(height * scale))
        disp = cv2.resize(bgr, (disp_w, disp_h))
        heat = cv2.resize(norm, (disp_w, disp_h))
        heatmap = cv2.applyColorMap(heat, cv2.COLORMAP_VIRIDIS)
        overlay = cv2.addWeighted(disp, 0.72, heatmap, 0.28, 0)
        if region_box:
            sx = int(region_box["x"] * scale)
            sy = int(region_box["y"] * scale)
            sw = int(region_box["width"] * scale)
            sh = int(region_box["height"] * scale)
            cv2.rectangle(overlay, (sx, sy), (sx + sw, sy + sh), (106, 166, 197), 2)
        ok, buf = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            saliency_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("utf-8")

        rgb_means = [_safe_float(np.mean(rgb_array[:, :, c]) / 255.0) for c in range(3)]
        rgb_stds = [_safe_float(np.std(rgb_array[:, :, c]) / 255.0) for c in range(3)]
        feature_vector: List[float] = (
            rgb_means
            + rgb_stds
            + [_safe_float(v) for v in hue_hist]
            + [
                _safe_float(brightness / 255.0),
                _safe_float(contrast / 255.0),
                _safe_float(min(1.0, laplacian_var / 1000.0)),
                edge_density,
                saturation_mean,
                vegetation_index,
            ]
        )
        cv_used = True
    except ImportError:
        gray = np.mean(rgb_array, axis=2)
        brightness = _safe_float(np.mean(gray))
        contrast = _safe_float(np.std(gray))
        laplacian_var = 0.0
        edge_density = 0.0
        saturation_mean = 0.0
        vegetation_index = 0.0
        rgb_means = [_safe_float(np.mean(rgb_array[:, :, c]) / 255.0) for c in range(3)]
        rgb_stds = [_safe_float(np.std(rgb_array[:, :, c]) / 255.0) for c in range(3)]
        feature_vector = rgb_means + rgb_stds + [_safe_float(brightness / 255.0), _safe_float(contrast / 255.0)]
        cv_used = False

    # Image quality warnings
    quality_notes: List[str] = []
    if brightness < 42:
        quality_notes.append("Low-light / nocturnal image detected — confidence may be reduced.")
    elif brightness > 225:
        quality_notes.append("Overexposed image detected — fine morphological details may be clipped.")
    if cv_used and laplacian_var < 60:
        quality_notes.append("Motion blur or low sharpness detected (Laplacian variance < 60).")
    if width < 224 or height < 224:
        quality_notes.append("Low resolution image (< 224px); upscaling may introduce classification artifacts.")

    return {
        "pil_image": img_rgb,
        "metadata": {
            "width": width,
            "height": height,
            "format": img_format,
            "mode": mode,
            "aspect_ratio": aspect_ratio,
        },
        "metrics": {
            "brightness": brightness,
            "contrast": contrast,
            "sharpness_laplacian": laplacian_var,
            "edge_density": edge_density,
            "saturation_mean": saturation_mean,
            "vegetation_coverage": vegetation_index,
            "opencv_enabled": cv_used,
        },
        "quality_notes": quality_notes,
        "saliency_region": region_box,
        "saliency_image": saliency_b64,
        "feature_vector": feature_vector,
    }


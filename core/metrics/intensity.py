import numpy as np


def compute_intensity(gray_image: np.ndarray, binary_mask: np.ndarray) -> dict:
    pixel_vals = gray_image[binary_mask > 0]
    area = float(np.sum(binary_mask))

    mean_val = float(np.mean(pixel_vals))
    min_val = float(np.min(pixel_vals))
    max_val = float(np.max(pixel_vals))
    std_val = float(np.std(pixel_vals))
    integrated_val = float(np.sum(pixel_vals))

    return {
        "mean": mean_val,
        "min": min_val,
        "max": max_val,
        "std": std_val,
        "integrated": integrated_val,
        "xai": {
            "mean_intensity": f"µ = (Σ I(x,y)) / N = {integrated_val:.1f} / {int(area)} = {mean_val:.2f}",
            "min_max_intensity": f"Min = {min_val:.1f}, Max = {max_val:.1f}",
            "std_intensity": f"σ = √( (Σ (I - µ)²) / N ) = {std_val:.2f}",
            "integrated_intensity": f"Int = N × µ = {int(area)} × {mean_val:.2f} = {integrated_val:.2f}"
        }
    }

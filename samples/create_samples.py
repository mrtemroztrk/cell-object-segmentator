"""
Sample Generator Script.
Generates synthetic organoid and cellular microscopy image pairs in samples/ directory
for instant testing and demonstration of Cellpose and Omnipose models.
"""

import cv2
import numpy as np
from pathlib import Path

SAMPLES_DIR = Path(__file__).resolve().parent

def create_synthetic_microscopy_pair():
    SAMPLES_DIR.mkdir(exist_ok=True)
    height, width = 512, 512

    # Image A: Brightfield/Phase organoid & cell population
    img_a = np.ones((height, width, 3), dtype=np.uint8) * 40 # Dark background

    # Add realistic background noise
    noise = np.random.normal(0, 8, (height, width, 3)).astype(np.int16)
    img_a = np.clip(img_a.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Draw organoids and single cells
    np.random.seed(101)
    
    # 1. Isolated Cells
    for _ in range(25):
        cx, cy = np.random.randint(40, width - 40), np.random.randint(40, height - 40)
        radius = np.random.randint(8, 20)
        color = (np.random.randint(180, 240), np.random.randint(180, 240), np.random.randint(190, 255))
        cv2.circle(img_a, (cx, cy), radius, color, -1)
        cv2.circle(img_a, (cx, cy), radius + 2, (100, 100, 120), 1)

    # 2. Overlapping / Stacked Cell Clusters
    cluster_centers = [(150, 150), (350, 300), (220, 380)]
    for ccx, ccy in cluster_centers:
        for offset in [(-12, -8), (8, 10), (0, 0), (-5, 12)]:
            cx, cy = ccx + offset[0], ccy + offset[1]
            radius = np.random.randint(14, 22)
            cv2.circle(img_a, (cx, cy), radius, (220, 230, 255), -1)
            cv2.circle(img_a, (cx, cy), radius + 1, (120, 130, 160), 1)

    # Image B: Fluorescent / Time T' pair
    img_b = img_a.copy()
    # Add slight shift and growth for timepoint T'
    M = np.float32([[1, 0, 3], [0, 1, 2]])
    img_b = cv2.warpAffine(img_b, M, (width, height))

    # Save pairs
    cv2.imwrite(str(SAMPLES_DIR / "organoid_pair_T0.png"), img_a)
    cv2.imwrite(str(SAMPLES_DIR / "organoid_pair_T1.png"), img_b)
    print(f"Sample images created in {SAMPLES_DIR}")

if __name__ == "__main__":
    create_synthetic_microscopy_pair()

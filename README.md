# Cell Object Segmentator

High-precision organoid and cell segmentation web platform using Cellpose models, with interactive analysis, matching, and Excel export.

## Features

- Cellpose v4 SAM-based segmentation (cpsam_v2, cpdino)
- Dual-viewport synchronized canvas with zoom-toward-mouse
- Interactive object inspection and removal
- Cell matching across timepoints (Hungarian algorithm)
- Grid overlay with adjustable size and opacity
- Watershed separation for overlapping cells
- Real-time GPU/VRAM/RAM monitoring
- Excel export with T0 vs T1 comparison

## Quick Start

```bash
pip install -r requirements.txt
python3 run.py
```

Open [http://127.0.0.1:8560](http://127.0.0.1:8560)

## Known Issues

- Cell matching across timepoints needs improvement: the Hungarian algorithm with distance/IoU constraints has limited accuracy for organoid time-series data

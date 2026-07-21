"""
Application Entry Point Launcher for Cell Object Detect V2.
Verifies system dependencies, prints GPU status, and starts Uvicorn server.
"""

import sys
import uvicorn
from config import HOST, PORT
from core.hardware import get_gpu_info

def main():
    print("=" * 65)
    print("        Cell Object Detect V2 - Segmentation System        ")
    print("=" * 65)

    gpu_info = get_gpu_info()
    print(f"[*] CUDA Available    : {gpu_info['cuda_available']}")
    print(f"[*] GPU Device        : {gpu_info['device_name']}")
    print(f"[*] Total VRAM        : {gpu_info['vram_total_gb']} GB")
    print(f"[*] Target Web Server : http://{HOST}:{PORT}")
    print("=" * 65)

    uvicorn.run("api.main:app", host=HOST, port=PORT, reload=False)

if __name__ == "__main__":
    main()

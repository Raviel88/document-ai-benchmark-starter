"""Print Python, PyTorch, CUDA and NVIDIA GPU details."""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")

    try:
        import torch
    except ImportError:
        print("PyTorch: NOT INSTALLED")
        print("Install a CUDA-enabled PyTorch build from https://pytorch.org/get-started/locally/")
        return

    print(f"PyTorch: {torch.__version__}")
    print(f"PyTorch CUDA runtime: {torch.version.cuda}")
    print(f"CUDA available to PyTorch: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            total_gib = props.total_memory / (1024**3)
            print(f"GPU {index}: {props.name}")
            print(f"  VRAM: {total_gib:.2f} GiB")
            print(f"  Compute capability: {props.major}.{props.minor}")
    else:
        print("No CUDA GPU detected by PyTorch. The project can still run on CPU, but training will be slow.")

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        print("\n--- nvidia-smi ---")
        try:
            result = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total,driver_version", "--format=csv"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            print(result.stdout.strip() or result.stderr.strip())
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"Could not run nvidia-smi: {exc}")
    else:
        print("nvidia-smi not found. Check that the NVIDIA driver is installed and on PATH.")


if __name__ == "__main__":
    main()

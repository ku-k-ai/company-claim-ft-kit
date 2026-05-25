from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import importlib
import platform
import sys


def check_import(name: str) -> str:
    try:
        mod = importlib.import_module(name)
        return getattr(mod, "__version__", "installed")
    except Exception as e:
        return f"NOT INSTALLED ({e.__class__.__name__}: {e})"


def main() -> None:
    print("Python:", sys.version)
    print("Platform:", platform.platform())
    for name in ["numpy", "pandas", "sklearn", "torch", "transformers", "datasets", "peft", "trl", "unsloth"]:
        print(f"{name}:", check_import(name))
    try:
        import torch

        print("CUDA available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("CUDA version:", torch.version.cuda)
            print("GPU count:", torch.cuda.device_count())
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"GPU {i}: {props.name}, VRAM={props.total_memory / 1024**3:.1f} GB")
            bf16 = torch.cuda.is_bf16_supported()
            print("bf16 supported:", bf16)
    except Exception as e:
        print("torch CUDA check failed:", repr(e))


if __name__ == "__main__":
    main()

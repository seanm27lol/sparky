import torch
import os
print(f"--- DIAGNOSTIC START ---")
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"Device Count: {torch.cuda.device_count()}")
print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not Set')}")
print(f"LD_LIBRARY_PATH: {os.environ.get('LD_LIBRARY_PATH', 'Not Set')}")
if not torch.cuda.is_available():
    print("POSSIBLE CAUSE: Drivers not loaded or library path missing.")
print(f"--- DIAGNOSTIC END ---")

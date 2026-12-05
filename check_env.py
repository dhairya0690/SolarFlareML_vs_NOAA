"""Check that the ME 597 environment is ready. Run: python check_env.py"""
import importlib
import platform
import sys

print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.machine()}")
if sys.version_info[:2] < (3, 10):
    print("  !! Python 3.10+ recommended (3.11 ideal)")

packages = ["numpy", "pandas", "pyarrow", "requests", "tqdm", "scipy",
            "sklearn", "matplotlib", "torch", "tensorflow"]
missing = []
for name in packages:
    try:
        mod = importlib.import_module(name)
        print(f"  ok  {name:12s} {getattr(mod, '__version__', '?')}")
    except Exception as e:  # ImportError or a broken install
        print(f"  --  {name:12s} MISSING ({type(e).__name__})")
        missing.append(name)

# PyTorch accelerator
try:
    import torch
    if torch.cuda.is_available():
        print(f"PyTorch GPU: CUDA - {torch.cuda.get_device_name(0)}")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        print("PyTorch GPU: Apple MPS")
    else:
        print("PyTorch GPU: none (CPU only) - fine for this project, but check the CUDA install on the Dell")
    x = torch.randn(256, 64)
    print(f"PyTorch test: matmul ok, result shape {tuple((x @ x.T).shape)}")
except Exception as e:
    print(f"PyTorch test failed: {e}")

# TensorFlow devices
try:
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow devices: {'GPU x' + str(len(gpus)) if gpus else 'CPU only (expected on Windows; fine)'}")
    m = tf.keras.Sequential([tf.keras.Input((4,)), tf.keras.layers.Dense(1, activation="sigmoid")])
    m.compile(optimizer="adam", loss="binary_crossentropy")
    print("TensorFlow test: Keras model built ok")
except Exception as e:
    print(f"TensorFlow test failed: {e}")

print("\nREADY" if not missing else f"\nInstall missing: {', '.join(missing)}")

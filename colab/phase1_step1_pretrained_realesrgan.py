"""
Phase 1 - Step 1
Pretrained Real-ESRGAN model download and load verification for local Jupyter Notebook.

How to use in Jupyter:
1. Open Jupyter Notebook from the project folder.
2. Copy this file into one notebook cell and run it.
3. If package installation happens in the current kernel, run the cell one more time.
4. If you prefer, you can also split it into multiple cells later.
"""

from pathlib import Path
from urllib.request import urlretrieve
import importlib
import subprocess
import sys


def running_in_notebook() -> bool:
    try:
        from IPython import get_ipython
    except ImportError:
        return False

    return get_ipython() is not None


if sys.version_info >= (3, 11):
    raise RuntimeError(
        "This notebook is using Python "
        f"{sys.version_info.major}.{sys.version_info.minor}, "
        "but Real-ESRGAN 0.3.0 / BasicSR 1.4.2 work more reliably with Python 3.9 or 3.10. "
        "Please switch your Jupyter kernel to a Python 3.9/3.10 environment and run again."
    )


# =========================
# Cell 1: Auto-install Required Packages
# =========================
REQUIRED_PACKAGES = {
    "torch": "torch",
    "basicsr": "basicsr==1.4.2",
    "realesrgan": "realesrgan==0.3.0",
    "torchvision": "torchvision",
}


def ensure_package(module_name: str, pip_spec: str) -> None:
    if importlib.util.find_spec(module_name) is not None:
        print(f"{module_name} is already installed.")
        return

    print(f"Installing {pip_spec} ...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_spec])
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"Failed to install {pip_spec} with Python "
            f"{sys.version_info.major}.{sys.version_info.minor}. "
            "If you are using Anaconda/Jupyter, create a Python 3.9 or 3.10 environment "
            "and run this notebook from that kernel."
        ) from error

    importlib.invalidate_caches()
    print(f"{pip_spec} installed successfully.")
    if running_in_notebook():
        print(
            "Notebook note: if the next import still fails in this kernel, "
            "run this cell again once."
        )


for module_name, pip_spec in REQUIRED_PACKAGES.items():
    ensure_package(module_name, pip_spec)


# =========================
# Cell 2: Torchvision Compatibility Fix
# =========================
import types

import torchvision


def patch_torchvision_functional_tensor() -> None:
    module_name = "torchvision.transforms.functional_tensor"
    if module_name in sys.modules:
        return

    try:
        from torchvision.transforms import _functional_tensor as functional_tensor
    except ImportError:
        shim_module = types.ModuleType(module_name)

        def rgb_to_grayscale(img, num_output_channels=1):
            from torchvision.transforms.functional import rgb_to_grayscale as tv_rgb_to_grayscale

            return tv_rgb_to_grayscale(img, num_output_channels=num_output_channels)

        shim_module.rgb_to_grayscale = rgb_to_grayscale
        sys.modules[module_name] = shim_module
        print("Created shim for torchvision.transforms.functional_tensor.")
        return

    sys.modules[module_name] = functional_tensor
    print("Patched torchvision.transforms.functional_tensor -> _functional_tensor")


patch_torchvision_functional_tensor()


# =========================
# Cell 3: Imports
# =========================
import torch
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer


# =========================
# Cell 4: Paths and Official Weight URL
# =========================
ROOT_DIR = Path.cwd() / "few_shot_realesrgan"
print(f"Using local root: {ROOT_DIR}")

WEIGHTS_DIR = ROOT_DIR / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "RealESRGAN_x4plus"
MODEL_PATH = WEIGHTS_DIR / f"{MODEL_NAME}.pth"
MODEL_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/"
    "v0.1.0/RealESRGAN_x4plus.pth"
)


# =========================
# Cell 5: Download Pretrained Weights
# =========================
def download_pretrained_weights(url: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        print(f"Weight already exists: {output_path}")
        return output_path

    print(f"Downloading pretrained weight from: {url}")
    urlretrieve(url, output_path)
    print(f"Saved to: {output_path}")
    return output_path


download_pretrained_weights(MODEL_URL, MODEL_PATH)


# =========================
# Cell 6: Build Real-ESRGAN Generator
# =========================
def build_realesrgan_generator() -> RRDBNet:
    return RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=4,
    )


generator = build_realesrgan_generator()
print(f"Generator class: {generator.__class__.__name__}")


# =========================
# Cell 7: Load State Dict and Verify
# =========================
def load_generator_checkpoint(
    model: torch.nn.Module, checkpoint_path: Path
) -> torch.nn.Module:
    load_kwargs = {"map_location": "cpu"}
    try:
        checkpoint = torch.load(checkpoint_path, weights_only=False, **load_kwargs)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, **load_kwargs)

    if isinstance(checkpoint, dict) and "params_ema" in checkpoint:
        state_dict = checkpoint["params_ema"]
        print("Loaded EMA parameters from checkpoint.")
    elif isinstance(checkpoint, dict) and "params" in checkpoint:
        state_dict = checkpoint["params"]
        print("Loaded standard parameters from checkpoint.")
    else:
        state_dict = checkpoint
        print("Loaded raw state dict from checkpoint.")

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


generator = load_generator_checkpoint(generator, MODEL_PATH)
print(f"Generator loaded successfully from: {MODEL_PATH}")


# =========================
# Cell 8: Wrap with RealESRGANer for Inference
# =========================
upsampler = RealESRGANer(
    scale=4,
    model_path=str(MODEL_PATH),
    model=generator,
    tile=0,
    tile_pad=10,
    pre_pad=0,
    half=torch.cuda.is_available(),
)

print("Pretrained Real-ESRGAN is ready.")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Weight path: {MODEL_PATH}")
if running_in_notebook():
    print("Jupyter run completed successfully.")

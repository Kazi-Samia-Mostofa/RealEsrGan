"""
Phase 1 - Step 7
Compare pretrained Real-ESRGAN with Step 5B perceptual 5-shot, 10-shot, and 20-shot models.

What this script does:
1. Loads the test LR-HR pairs.
2. Evaluates the pretrained Real-ESRGAN baseline.
3. Evaluates each available Step 5B perceptual checkpoint.
4. Saves a final comparison CSV and summary TXT.

How to use in Jupyter:
1. Open Jupyter from the project folder when possible.
2. If Jupyter was started from somewhere else, set `PROJECT_ROOT_OVERRIDE`.
3. Make sure Step 5B and Step 6B5/6B10/6B20 have been run for the shot counts you want to compare.
4. Then run the whole file in one cell.
"""

from pathlib import Path
import csv
import importlib
import math
import subprocess
import sys
import types

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision


# BasicSR 1.4.2 imports an older torchvision module path that newer
# torchvision versions no longer expose. Register a small compatibility alias
# before importing BasicSR.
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

from basicsr.archs.rrdbnet_arch import RRDBNet


# =========================
# Cell 1: Optional Dependencies
# =========================
def ensure_package(module_name: str, pip_spec: str) -> None:
    if importlib.util.find_spec(module_name) is not None:
        print(f"{module_name} is already installed.")
        return
    print(f"Installing {pip_spec} ...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_spec])
    importlib.invalidate_caches()
    print(f"{pip_spec} installed successfully.")


ensure_package("skimage", "scikit-image")
ensure_package("lpips", "lpips")

from skimage.metrics import structural_similarity as ssim_metric
import lpips


# =========================
# Cell 2: Device and Paths
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LPIPS_DEVICE = torch.device("cpu")
print(f"Using device: {DEVICE}")
print(f"Using LPIPS device: {LPIPS_DEVICE}")

PROJECT_ROOT_OVERRIDE = Path(r"E:\converence\converence")


def find_project_root() -> Path | None:
    candidate_roots = []

    cwd = Path.cwd()
    candidate_roots.extend([cwd, *cwd.parents])

    file_path = globals().get("__file__")
    if file_path:
        script_dir = Path(file_path).resolve().parent
        candidate_roots.extend([script_dir, *script_dir.parents])

    seen = set()
    for candidate in candidate_roots:
        if candidate in seen:
            continue
        seen.add(candidate)

        has_colab = (candidate / "colab").is_dir()
        has_readme = (candidate / "README.md").is_file()
        if has_colab and has_readme:
            return candidate

    return None


if "google.colab" in sys.modules:
    ROOT_DIR = Path("/content/few_shot_realesrgan")
else:
    project_root = PROJECT_ROOT_OVERRIDE or find_project_root()
    if project_root is None:
        raise RuntimeError(
            "Could not find the project root automatically.\n"
            "Set `PROJECT_ROOT_OVERRIDE` to your repo folder, for example:\n"
            r'PROJECT_ROOT_OVERRIDE = Path(r"E:\converence\converence")'
        )

    ROOT_DIR = project_root / "few_shot_realesrgan"
    print(f"Running outside Colab. Using project root: {project_root}")
    print(f"Using local root: {ROOT_DIR}")

DATA_DIR = ROOT_DIR / "data"
WEIGHTS_DIR = ROOT_DIR / "weights"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
COMPARE_DIR = ROOT_DIR / "comparison"
COMPARE_DIR.mkdir(parents=True, exist_ok=True)

TEST_LR_DIR = DATA_DIR / "lr_x4" / "test"
TEST_HR_DIR = DATA_DIR / "hr" / "test"

SCALE = 4
NUM_WORKERS = 0 if sys.platform.startswith("win") else 2
VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
COMPARE_CSV_PATH = COMPARE_DIR / "model_comparison_perceptual_from5r.csv"
COMPARE_SUMMARY_PATH = COMPARE_DIR / "model_comparison_perceptual_from5r_summary.txt"

MODEL_SPECS = [
    {
        "label": "pretrained",
        "checkpoint_path": WEIGHTS_DIR / "RealESRGAN_x4plus.pth",
        "required": True,
    },
    {
        "label": "5_shot_perceptual_from5r",
        "checkpoint_path": CHECKPOINT_DIR / "realesrgan_x4_perceptual_from5r_5shot.pth",
        "required": False,
    },
    {
        "label": "10_shot_perceptual_from5r",
        "checkpoint_path": CHECKPOINT_DIR / "realesrgan_x4_perceptual_from5r_10shot.pth",
        "required": False,
    },
    {
        "label": "20_shot_perceptual_from5r",
        "checkpoint_path": CHECKPOINT_DIR / "realesrgan_x4_perceptual_from5r_20shot.pth",
        "required": False,
    },
]

for required_folder in [TEST_LR_DIR, TEST_HR_DIR, WEIGHTS_DIR]:
    if not required_folder.exists():
        raise FileNotFoundError(
            f"Missing required path: {required_folder}\n"
            "Run the earlier steps first so the test data and weights exist."
        )

print("Checkpoint availability:")
for model_spec in MODEL_SPECS:
    checkpoint_path = model_spec["checkpoint_path"]
    status = "FOUND" if checkpoint_path.is_file() else "MISSING"
    print(f"  {model_spec['label']}: {status} | {checkpoint_path}")


# =========================
# Cell 3: Utility Helpers
# =========================
def collect_aligned_pairs(lr_dir: Path, hr_dir: Path) -> list[tuple[Path, Path]]:
    lr_files = sorted(
        [path for path in lr_dir.iterdir() if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS]
    )
    hr_files = sorted(
        [path for path in hr_dir.iterdir() if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS]
    )

    lr_map = {path.name: path for path in lr_files}
    hr_map = {path.name: path for path in hr_files}

    if set(lr_map) != set(hr_map):
        missing_in_lr = sorted(set(hr_map) - set(lr_map))
        missing_in_hr = sorted(set(lr_map) - set(hr_map))
        raise RuntimeError(
            "LR-HR filenames are not aligned.\n"
            f"Missing in LR: {missing_in_lr[:5]}\n"
            f"Missing in HR: {missing_in_hr[:5]}"
        )

    return [(lr_map[name], hr_map[name]) for name in sorted(lr_map)]


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    image_np = np.array(image).astype(np.float32) / 255.0
    if image_np.ndim == 2:
        image_np = np.stack([image_np] * 3, axis=-1)
    image_np = np.transpose(image_np, (2, 0, 1))
    return torch.from_numpy(image_np)


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(pred, target).item()
    if mse == 0:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def compute_ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    pred_np = np.transpose(pred_np, (1, 2, 0))
    target_np = np.transpose(target_np, (1, 2, 0))
    return float(ssim_metric(target_np, pred_np, channel_axis=2, data_range=1.0))


class PairedImageDataset(Dataset):
    def __init__(self, lr_dir: Path, hr_dir: Path) -> None:
        self.pairs = collect_aligned_pairs(lr_dir, hr_dir)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        lr_path, hr_path = self.pairs[index]
        with Image.open(lr_path) as lr_img:
            lr_tensor = pil_to_tensor(lr_img.convert("RGB"))
        with Image.open(hr_path) as hr_img:
            hr_tensor = pil_to_tensor(hr_img.convert("RGB"))
        return lr_tensor, hr_tensor, lr_path.name


# =========================
# Cell 4: Model Helpers
# =========================
def build_realesrgan_generator() -> RRDBNet:
    return RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=SCALE,
    )


def load_generator_checkpoint(model: torch.nn.Module, checkpoint_path: Path) -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "params_ema" in checkpoint:
        state_dict = checkpoint["params_ema"]
        print(f"Loaded EMA parameters from: {checkpoint_path.name}")
    elif isinstance(checkpoint, dict) and "params" in checkpoint:
        state_dict = checkpoint["params"]
        print(f"Loaded standard parameters from: {checkpoint_path.name}")
    else:
        state_dict = checkpoint
        print(f"Loaded raw state dict from: {checkpoint_path.name}")
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    lpips_model: lpips.LPIPS,
) -> dict[str, float]:
    total_psnr = 0.0
    total_ssim = 0.0
    total_lpips = 0.0

    for lr_tensor, hr_tensor, _ in loader:
        lr_tensor = lr_tensor.to(DEVICE, non_blocking=True)
        hr_tensor = hr_tensor.to(DEVICE, non_blocking=True)

        pred = torch.clamp(model(lr_tensor), 0.0, 1.0)
        pred_image = pred[0]
        hr_image = hr_tensor[0]

        total_psnr += compute_psnr(pred_image, hr_image)
        total_ssim += compute_ssim(pred_image, hr_image)

        pred_lpips = pred.detach().to(LPIPS_DEVICE) * 2.0 - 1.0
        hr_lpips = hr_tensor.detach().to(LPIPS_DEVICE) * 2.0 - 1.0
        total_lpips += float(lpips_model(pred_lpips, hr_lpips).mean().item())

        del pred, pred_image, hr_image, pred_lpips, hr_lpips, lr_tensor, hr_tensor
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    total_count = len(loader)
    return {
        "psnr": total_psnr / total_count,
        "ssim": total_ssim / total_count,
        "lpips": total_lpips / total_count,
    }


# =========================
# Cell 5: Test Loader and LPIPS
# =========================
test_dataset = PairedImageDataset(TEST_LR_DIR, TEST_HR_DIR)
test_loader = DataLoader(
    test_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=DEVICE.type == "cuda",
)

lpips_model = lpips.LPIPS(net="alex").to(LPIPS_DEVICE)
lpips_model.eval()

print(f"Test pairs: {len(test_dataset)}")


# =========================
# Cell 6: Comparison Loop
# =========================
comparison_rows = []

for model_spec in MODEL_SPECS:
    checkpoint_path = model_spec["checkpoint_path"]
    if not checkpoint_path.is_file():
        if model_spec["required"]:
            raise FileNotFoundError(
                f"Missing required checkpoint: {checkpoint_path}\n"
                "Make sure the pretrained Real-ESRGAN weight exists."
            )

        print(f"Skipping {model_spec['label']} because checkpoint was not found: {checkpoint_path}")
        continue

    print("-" * 70)
    print(f"Evaluating: {model_spec['label']}")

    model = build_realesrgan_generator()
    model = load_generator_checkpoint(model, checkpoint_path)
    model = model.to(DEVICE)

    metrics = evaluate_model(model, test_loader, lpips_model)
    row = {
        "model": model_spec["label"],
        "checkpoint_path": str(checkpoint_path),
        "test_pairs": len(test_dataset),
        "psnr": round(metrics["psnr"], 4),
        "ssim": round(metrics["ssim"], 4),
        "lpips": round(metrics["lpips"], 4),
    }
    comparison_rows.append(row)

    print(
        f"{row['model']} | "
        f"PSNR={row['psnr']} | "
        f"SSIM={row['ssim']} | "
        f"LPIPS={row['lpips']}"
    )

if not comparison_rows:
    raise RuntimeError("No models were evaluated. Check that the pretrained/fine-tuned checkpoints exist.")


# =========================
# Cell 7: Save Comparison Table
# =========================
with open(COMPARE_CSV_PATH, "w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(
        csv_file,
        fieldnames=["model", "checkpoint_path", "test_pairs", "psnr", "ssim", "lpips"],
    )
    writer.writeheader()
    writer.writerows(comparison_rows)

with open(COMPARE_SUMMARY_PATH, "w", encoding="utf-8") as summary_file:
    summary_file.write("Model comparison on the held-out test set\n")
    summary_file.write(f"Test pairs: {len(test_dataset)}\n\n")
    for row in comparison_rows:
        summary_file.write(
            f"{row['model']}: "
            f"PSNR={row['psnr']}, "
            f"SSIM={row['ssim']}, "
            f"LPIPS={row['lpips']}, "
            f"checkpoint={row['checkpoint_path']}\n"
        )


# =========================
# Cell 8: Final Summary
# =========================
print("-" * 70)
print("Model comparison completed.")
for row in comparison_rows:
    print(
        f"{row['model']} | "
        f"PSNR={row['psnr']} | "
        f"SSIM={row['ssim']} | "
        f"LPIPS={row['lpips']}"
    )
print(f"Saved comparison CSV to: {COMPARE_CSV_PATH}")
print(f"Saved comparison summary to: {COMPARE_SUMMARY_PATH}")

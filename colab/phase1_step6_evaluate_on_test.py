"""
Phase 1 - Step 6
Evaluate the fine-tuned Real-ESRGAN generator on the test split.

Metrics:
- PSNR
- SSIM
- LPIPS (optional, auto-installed if missing)

How to use in Jupyter:
1. Open Jupyter from the project folder when possible.
2. If Jupyter was started from somewhere else, set `PROJECT_ROOT_OVERRIDE`.
3. Make sure Step 5R already created the retrained checkpoint.
4. Then run the whole file in one cell.
"""

from pathlib import Path
import csv
import importlib
import math
import subprocess
import sys

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from basicsr.archs.rrdbnet_arch import RRDBNet


# =========================
# Cell 1: Optional Metric Dependencies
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
print(f"Using device: {DEVICE}")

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
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
EVAL_DIR = ROOT_DIR / "evaluation"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

SHOT_COUNT = 5
SCALE = 4
MODEL_PATH = CHECKPOINT_DIR / f"realesrgan_x4_retrained_history_{SHOT_COUNT}shot.pth"

TEST_LR_DIR = DATA_DIR / "lr_x4" / "test"
TEST_HR_DIR = DATA_DIR / "hr" / "test"

OUTPUT_DIR = EVAL_DIR / f"{SHOT_COUNT}_shot_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METRICS_CSV_PATH = EVAL_DIR / f"{SHOT_COUNT}_shot_test_metrics.csv"
SUMMARY_TXT_PATH = EVAL_DIR / f"{SHOT_COUNT}_shot_test_summary.txt"

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
SAVE_FIRST_N_OUTPUTS = 10
NUM_WORKERS = 0 if sys.platform.startswith("win") else 2

for required_folder in [TEST_LR_DIR, TEST_HR_DIR]:
    if not required_folder.is_dir():
        raise FileNotFoundError(
            f"Missing required test folder: {required_folder}\n"
            "Run Step 2 and Step 3 first so the test LR/HR folders exist."
        )

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Missing Step 5R retrained checkpoint: {MODEL_PATH}\n"
        "Run Step 5R first so the checkpoint is created."
    )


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


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    array = tensor.detach().cpu().clamp(0.0, 1.0).numpy()
    array = np.transpose(array, (1, 2, 0))
    array = (array * 255.0).round().astype(np.uint8)
    return Image.fromarray(array)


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
# Cell 4: Build and Load Generator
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


generator = build_realesrgan_generator()
generator = load_generator_checkpoint(generator, MODEL_PATH)
generator = generator.to(DEVICE)

print(f"Loaded Step 5R retrained checkpoint from: {MODEL_PATH}")


# =========================
# Cell 5: Test Loader and LPIPS Model
# =========================
test_dataset = PairedImageDataset(TEST_LR_DIR, TEST_HR_DIR)
test_loader = DataLoader(
    test_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=DEVICE.type == "cuda",
)

lpips_model = lpips.LPIPS(net="alex").to(DEVICE)
lpips_model.eval()

print(f"Test pairs: {len(test_dataset)}")


# =========================
# Cell 6: Evaluation Loop
# =========================
all_metrics = []
total_psnr = 0.0
total_ssim = 0.0
total_lpips = 0.0

with torch.no_grad():
    for index, (lr_tensor, hr_tensor, file_name) in enumerate(test_loader, start=1):
        lr_tensor = lr_tensor.to(DEVICE, non_blocking=True)
        hr_tensor = hr_tensor.to(DEVICE, non_blocking=True)

        pred = torch.clamp(generator(lr_tensor), 0.0, 1.0)

        pred_image = pred[0]
        hr_image = hr_tensor[0]

        psnr_value = compute_psnr(pred_image, hr_image)
        ssim_value = compute_ssim(pred_image, hr_image)

        pred_lpips = pred * 2.0 - 1.0
        hr_lpips = hr_tensor * 2.0 - 1.0
        lpips_value = float(lpips_model(pred_lpips, hr_lpips).mean().item())

        total_psnr += psnr_value
        total_ssim += ssim_value
        total_lpips += lpips_value

        item = {
            "file_name": file_name[0],
            "psnr": psnr_value,
            "ssim": ssim_value,
            "lpips": lpips_value,
        }
        all_metrics.append(item)

        if index <= SAVE_FIRST_N_OUTPUTS:
            output_image = tensor_to_pil(pred_image)
            output_path = OUTPUT_DIR / file_name[0]
            output_image.save(output_path)

        if index <= 3 or index % 10 == 0 or index == len(test_loader):
            print(
                f"Processed {index}/{len(test_loader)} | "
                f"PSNR={psnr_value:.4f} | SSIM={ssim_value:.4f} | LPIPS={lpips_value:.4f}"
            )


# =========================
# Cell 7: Save Metrics
# =========================
avg_psnr = total_psnr / len(all_metrics)
avg_ssim = total_ssim / len(all_metrics)
avg_lpips = total_lpips / len(all_metrics)

with open(METRICS_CSV_PATH, "w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=["file_name", "psnr", "ssim", "lpips"])
    writer.writeheader()
    writer.writerows(all_metrics)

with open(SUMMARY_TXT_PATH, "w", encoding="utf-8") as summary_file:
    summary_file.write(f"Shot count: {SHOT_COUNT}\n")
    summary_file.write(f"Checkpoint: {MODEL_PATH}\n")
    summary_file.write(f"Test pairs: {len(all_metrics)}\n")
    summary_file.write(f"Average PSNR: {avg_psnr:.4f}\n")
    summary_file.write(f"Average SSIM: {avg_ssim:.4f}\n")
    summary_file.write(f"Average LPIPS: {avg_lpips:.4f}\n")
    summary_file.write(f"Saved outputs: {min(SAVE_FIRST_N_OUTPUTS, len(all_metrics))}\n")
    summary_file.write(f"Outputs directory: {OUTPUT_DIR}\n")
    summary_file.write(f"Metrics CSV: {METRICS_CSV_PATH}\n")


# =========================
# Cell 8: Final Summary
# =========================
print("Test evaluation completed.")
print(f"Shot count: {SHOT_COUNT}")
print(f"Average PSNR: {avg_psnr:.4f}")
print(f"Average SSIM: {avg_ssim:.4f}")
print(f"Average LPIPS: {avg_lpips:.4f}")
print(f"Saved sample outputs to: {OUTPUT_DIR}")
print(f"Saved per-image metrics to: {METRICS_CSV_PATH}")
print(f"Saved summary to: {SUMMARY_TXT_PATH}")


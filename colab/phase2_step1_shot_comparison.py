"""
Phase 2 - Step 1
Run a full shot-count comparison for 5-shot, 10-shot, and 20-shot.

What this script does:
1. Loads the pretrained Real-ESRGAN generator for each shot count.
2. Fine-tunes on the selected few-shot subset.
3. Evaluates on validation and test sets.
4. Saves per-shot checkpoints and a final comparison CSV.

How to use in Jupyter:
1. Open Jupyter from the project folder with the `.venv310` kernel.
2. Copy this file into one notebook cell and run it.
3. For a quick smoke test, reduce `NUM_EPOCHS` and `PATCHES_PER_IMAGE` first.
"""

from pathlib import Path
import copy
import csv
import importlib
import math
import random
import subprocess
import sys

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset

from basicsr.archs.rrdbnet_arch import RRDBNet


# =========================
# Cell 1: Notebook Helpers
# =========================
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
        "but this Real-ESRGAN setup is intended for Python 3.9 or 3.10. "
        "Please switch your Jupyter kernel to the project `.venv310` environment."
    )


# =========================
# Cell 2: Optional Dependencies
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

USE_LPIPS = True
if USE_LPIPS:
    ensure_package("lpips", "lpips")

from skimage.metrics import structural_similarity as ssim_metric

if USE_LPIPS:
    import lpips


# =========================
# Cell 3: Reproducibility and Device
# =========================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
if DEVICE.type != "cuda":
    raise RuntimeError(
        "GPU is not enabled in this kernel. "
        "Please switch Jupyter to the `.venv310` GPU-enabled kernel and run again."
    )


# =========================
# Cell 4: Paths and Config
# =========================
if "google.colab" in sys.modules:
    ROOT_DIR = Path("/content/few_shot_realesrgan")
else:
    ROOT_DIR = Path.cwd() / "few_shot_realesrgan"
    print(f"Running outside Colab. Using local root: {ROOT_DIR}")

DATA_DIR = ROOT_DIR / "data"
WEIGHTS_DIR = ROOT_DIR / "weights"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
PHASE2_DIR = ROOT_DIR / "phase2_outputs"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
PHASE2_DIR.mkdir(parents=True, exist_ok=True)

PRETRAINED_WEIGHT_PATH = WEIGHTS_DIR / "RealESRGAN_x4plus.pth"

TRAIN_FEW_SHOT_ROOT = DATA_DIR / "few_shot"
VAL_LR_DIR = DATA_DIR / "lr_x4" / "val"
VAL_HR_DIR = DATA_DIR / "hr" / "val"
TEST_LR_DIR = DATA_DIR / "lr_x4" / "test"
TEST_HR_DIR = DATA_DIR / "hr" / "test"

SHOT_COUNTS = [5, 10, 20]
SCALE = 4
CROP_SIZE_HR = 256
BATCH_SIZE = 2
NUM_WORKERS = 0 if sys.platform.startswith("win") or running_in_notebook() else 2
PATCHES_PER_IMAGE = 64
NUM_EPOCHS = 20
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.0
EDGE_LOSS_WEIGHT = 0.05
GRAD_CLIP_NORM = 1.0
SAVE_FIRST_N_TEST_OUTPUTS = 5

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

COMPARISON_CSV_PATH = PHASE2_DIR / "shot_comparison_results.csv"


# =========================
# Cell 5: Sanity Checks
# =========================
def require_existing_path(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"{label} not found: {path}\n"
            "Please run the earlier phase scripts first so the dataset/checkpoints exist."
        )


require_existing_path(DATA_DIR, "Data directory")
require_existing_path(WEIGHTS_DIR, "Weights directory")
require_existing_path(PRETRAINED_WEIGHT_PATH, "Pretrained Real-ESRGAN weight")
require_existing_path(VAL_LR_DIR, "Validation LR directory")
require_existing_path(VAL_HR_DIR, "Validation HR directory")
require_existing_path(TEST_LR_DIR, "Test LR directory")
require_existing_path(TEST_HR_DIR, "Test HR directory")

for shot_count in SHOT_COUNTS:
    require_existing_path(TRAIN_FEW_SHOT_ROOT / f"{shot_count}_shot" / "lr", f"{shot_count}-shot LR subset")
    require_existing_path(TRAIN_FEW_SHOT_ROOT / f"{shot_count}_shot" / "hr", f"{shot_count}-shot HR subset")


# =========================
# Cell 6: Utility Helpers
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


def rgb_to_gray(tensor: torch.Tensor) -> torch.Tensor:
    r = tensor[:, 0:1, :, :]
    g = tensor[:, 1:2, :, :]
    b = tensor[:, 2:3, :, :]
    return 0.299 * r + 0.587 * g + 0.114 * b


def edge_map(tensor: torch.Tensor) -> torch.Tensor:
    gray = rgb_to_gray(tensor)
    sobel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=gray.dtype, device=gray.device
    ).view(1, 1, 3, 3)
    sobel_y = torch.tensor(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=gray.dtype, device=gray.device
    ).view(1, 1, 3, 3)
    grad_x = F.conv2d(gray, sobel_x, padding=1)
    grad_y = F.conv2d(gray, sobel_y, padding=1)
    return torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + 1e-6)


class CharbonnierLoss(nn.Module):
    def __init__(self, epsilon: float = 1e-3) -> None:
        super().__init__()
        self.epsilon = epsilon

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.sqrt((pred - target).pow(2) + self.epsilon**2))


# =========================
# Cell 7: Dataset Classes
# =========================
class FewShotPatchDataset(Dataset):
    def __init__(
        self,
        lr_dir: Path,
        hr_dir: Path,
        crop_size_hr: int,
        scale: int,
        patches_per_image: int,
    ) -> None:
        self.pairs = collect_aligned_pairs(lr_dir, hr_dir)
        self.crop_size_hr = crop_size_hr
        self.crop_size_lr = crop_size_hr // scale
        self.scale = scale
        self.patches_per_image = patches_per_image

    def __len__(self) -> int:
        return len(self.pairs) * self.patches_per_image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        pair_index = index % len(self.pairs)
        lr_path, hr_path = self.pairs[pair_index]

        with Image.open(lr_path) as lr_img:
            lr_img = lr_img.convert("RGB")
            lr_w, lr_h = lr_img.size

            max_x = max(0, lr_w - self.crop_size_lr)
            max_y = max(0, lr_h - self.crop_size_lr)
            x = random.randint(0, max_x) if max_x > 0 else 0
            y = random.randint(0, max_y) if max_y > 0 else 0
            lr_patch = lr_img.crop((x, y, x + self.crop_size_lr, y + self.crop_size_lr))

        with Image.open(hr_path) as hr_img:
            hr_img = hr_img.convert("RGB")
            hx = x * self.scale
            hy = y * self.scale
            hr_patch = hr_img.crop((hx, hy, hx + self.crop_size_hr, hy + self.crop_size_hr))

        return pil_to_tensor(lr_patch), pil_to_tensor(hr_patch)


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
# Cell 8: Model Helpers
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


def load_generator_checkpoint(model: nn.Module, checkpoint_path: Path) -> nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "params_ema" in checkpoint:
        state_dict = checkpoint["params_ema"]
        print("Loaded EMA parameters from pretrained checkpoint.")
    elif isinstance(checkpoint, dict) and "params" in checkpoint:
        state_dict = checkpoint["params"]
        print("Loaded standard parameters from pretrained checkpoint.")
    else:
        state_dict = checkpoint
        print("Loaded raw state dict from pretrained checkpoint.")
    model.load_state_dict(state_dict, strict=True)
    return model


pixel_loss_fn = CharbonnierLoss()


def compute_edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(edge_map(pred), edge_map(target))


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_psnr = 0.0

    for lr_tensor, hr_tensor, _ in loader:
        lr_tensor = lr_tensor.to(DEVICE, non_blocking=True)
        hr_tensor = hr_tensor.to(DEVICE, non_blocking=True)

        pred = torch.clamp(model(lr_tensor), 0.0, 1.0)
        pixel_loss = pixel_loss_fn(pred, hr_tensor)
        edge_loss = compute_edge_loss(pred, hr_tensor)
        loss = pixel_loss + EDGE_LOSS_WEIGHT * edge_loss

        total_loss += loss.item()
        total_psnr += compute_psnr(pred, hr_tensor)

    return total_loss / len(loader), total_psnr / len(loader)


@torch.no_grad()
def evaluate_on_test(
    model: nn.Module,
    loader: DataLoader,
    shot_count: int,
    lpips_model=None,
) -> dict:
    model.eval()
    total_psnr = 0.0
    total_ssim = 0.0
    total_lpips = 0.0

    output_dir = PHASE2_DIR / f"{shot_count}_shot_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    for index, (lr_tensor, hr_tensor, file_name) in enumerate(loader, start=1):
        lr_tensor = lr_tensor.to(DEVICE, non_blocking=True)
        hr_tensor = hr_tensor.to(DEVICE, non_blocking=True)

        pred = torch.clamp(model(lr_tensor), 0.0, 1.0)
        pred_image = pred[0]
        hr_image = hr_tensor[0]

        total_psnr += compute_psnr(pred_image, hr_image)
        total_ssim += compute_ssim(pred_image, hr_image)

        if lpips_model is not None:
            pred_lpips = pred * 2.0 - 1.0
            hr_lpips = hr_tensor * 2.0 - 1.0
            total_lpips += float(lpips_model(pred_lpips, hr_lpips).mean().item())

        if index <= SAVE_FIRST_N_TEST_OUTPUTS:
            output_path = output_dir / file_name[0]
            tensor_to_pil(pred_image).save(output_path)

    count = len(loader)
    return {
        "test_psnr": total_psnr / count,
        "test_ssim": total_ssim / count,
        "test_lpips": (total_lpips / count) if lpips_model is not None else -1.0,
        "saved_outputs_dir": str(output_dir),
    }


# =========================
# Cell 9: Shared Validation/Test Loaders
# =========================
val_dataset = PairedImageDataset(VAL_LR_DIR, VAL_HR_DIR)
test_dataset = PairedImageDataset(TEST_LR_DIR, TEST_HR_DIR)

val_loader = DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
)
test_loader = DataLoader(
    test_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
)

lpips_model = None
if USE_LPIPS:
    lpips_model = lpips.LPIPS(net="alex").to(DEVICE)
    lpips_model.eval()

print(f"Validation pairs: {len(val_dataset)}")
print(f"Test pairs: {len(test_dataset)}")
print(f"Training shot counts: {SHOT_COUNTS}")
print(f"Results will be saved to: {PHASE2_DIR}")


# =========================
# Cell 10: Main Comparison Loop
# =========================
comparison_rows = []

for shot_count in SHOT_COUNTS:
    print("=" * 70)
    print(f"Starting experiment for {shot_count}-shot")

    train_lr_dir = TRAIN_FEW_SHOT_ROOT / f"{shot_count}_shot" / "lr"
    train_hr_dir = TRAIN_FEW_SHOT_ROOT / f"{shot_count}_shot" / "hr"
    train_pairs = collect_aligned_pairs(train_lr_dir, train_hr_dir)

    train_dataset = FewShotPatchDataset(
        lr_dir=train_lr_dir,
        hr_dir=train_hr_dir,
        crop_size_hr=CROP_SIZE_HR,
        scale=SCALE,
        patches_per_image=PATCHES_PER_IMAGE,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    model = build_realesrgan_generator()
    model = load_generator_checkpoint(model, PRETRAINED_WEIGHT_PATH)
    model = model.to(DEVICE)

    print(
        f"{shot_count}-shot setup | "
        f"train_pairs={len(train_pairs)} | "
        f"train_patches_per_epoch={len(train_dataset)}"
    )

    optimizer = Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_val_psnr = -float("inf")
    best_state_dict = None
    save_path = CHECKPOINT_DIR / f"realesrgan_x4_finetuned_{shot_count}shot_phase2.pth"

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for lr_batch, hr_batch in train_loader:
            lr_batch = lr_batch.to(DEVICE, non_blocking=True)
            hr_batch = hr_batch.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred = model(lr_batch)

            pixel_loss = pixel_loss_fn(pred, hr_batch)
            edge_loss = compute_edge_loss(pred, hr_batch)
            loss = pixel_loss + EDGE_LOSS_WEIGHT * edge_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
            optimizer.step()

            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)
        val_loss, val_psnr = validate(model, val_loader)

        print(
            f"[{shot_count}-shot] Epoch {epoch:02d}/{NUM_EPOCHS} | "
            f"train_loss={avg_train_loss:.6f} | "
            f"val_loss={val_loss:.6f} | "
            f"val_psnr={val_psnr:.4f}"
        )

        if val_psnr > best_val_psnr:
            best_val_psnr = val_psnr
            best_state_dict = copy.deepcopy(model.state_dict())
            torch.save(best_state_dict, save_path)

    if best_state_dict is None:
        raise RuntimeError(f"No best checkpoint was captured for {shot_count}-shot.")

    model.load_state_dict(best_state_dict)
    test_metrics = evaluate_on_test(model, test_loader, shot_count, lpips_model=lpips_model)

    row = {
        "shot_count": shot_count,
        "train_pairs": len(train_pairs),
        "best_val_psnr": round(best_val_psnr, 4),
        "test_psnr": round(test_metrics["test_psnr"], 4),
        "test_ssim": round(test_metrics["test_ssim"], 4),
        "test_lpips": round(test_metrics["test_lpips"], 4) if USE_LPIPS else "not_run",
        "checkpoint_path": str(save_path),
        "outputs_dir": test_metrics["saved_outputs_dir"],
    }
    comparison_rows.append(row)

    print(
        f"Finished {shot_count}-shot | "
        f"best_val_psnr={row['best_val_psnr']} | "
        f"test_psnr={row['test_psnr']} | "
        f"test_ssim={row['test_ssim']} | "
        f"test_lpips={row['test_lpips']}"
    )


# =========================
# Cell 11: Save Comparison Table
# =========================
with open(COMPARISON_CSV_PATH, "w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(
        csv_file,
        fieldnames=[
            "shot_count",
            "train_pairs",
            "best_val_psnr",
            "test_psnr",
            "test_ssim",
            "test_lpips",
            "checkpoint_path",
            "outputs_dir",
        ],
    )
    writer.writeheader()
    writer.writerows(comparison_rows)


# =========================
# Cell 12: Final Summary
# =========================
print("=" * 70)
print("Phase 2 Step 1 comparison completed.")
for row in comparison_rows:
    print(
        f"{row['shot_count']}-shot | "
        f"val_psnr={row['best_val_psnr']} | "
        f"test_psnr={row['test_psnr']} | "
        f"test_ssim={row['test_ssim']} | "
        f"test_lpips={row['test_lpips']}"
    )
print(f"Saved comparison CSV to: {COMPARISON_CSV_PATH}")

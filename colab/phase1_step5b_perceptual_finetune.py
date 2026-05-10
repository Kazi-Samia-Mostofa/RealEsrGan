"""
Phase 1 - Step 5B
Perceptual few-shot fine-tuning for Real-ESRGAN.

This is an additional experiment after Step 5R. It tries to reduce LPIPS and
preserve visual sharpness by using a smaller learning rate, fewer epochs, and a
mixed loss:

    pixel loss + edge loss + LPIPS perceptual loss

It starts from the Step 5R retrained checkpoints and saves new perceptual
checkpoints without overwriting the Step 5R checkpoints.

How to use in Jupyter:
1. Run Step 2, Step 3, Step 4 first.
2. Make sure Step 5R has created the retrained checkpoints.
3. Run this whole file in one cell.
4. After this finishes, evaluate these checkpoints for comparison.
"""

from pathlib import Path
from urllib.request import urlretrieve
import copy
import gc
import importlib
import math
import os
import random
import subprocess
import sys
import types

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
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

from basicsr.archs.rrdbnet_arch import RRDBNet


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
# Cell 1: Reproducibility and Device
# =========================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
if DEVICE.type != "cuda":
    raise RuntimeError("GPU is not enabled. Please turn on GPU before training.")


# =========================
# Cell 2: Paths and Config
# =========================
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
        if (candidate / "colab").is_dir() and (candidate / "README.md").is_file():
            return candidate
    return None


if "google.colab" in sys.modules:
    ROOT_DIR = Path("/content/few_shot_realesrgan")
else:
    project_root = PROJECT_ROOT_OVERRIDE or find_project_root()
    if project_root is None:
        raise RuntimeError(
            "Could not find the project root automatically.\n"
            r'Set PROJECT_ROOT_OVERRIDE, for example: Path(r"E:\converence\converence")'
        )
    ROOT_DIR = project_root / "few_shot_realesrgan"
    print(f"Running outside Colab. Using project root: {project_root}")
    print(f"Using local root: {ROOT_DIR}")


DATA_DIR = ROOT_DIR / "data"
WEIGHTS_DIR = ROOT_DIR / "weights"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "RealESRGAN_x4plus"
PRETRAINED_WEIGHT_PATH = WEIGHTS_DIR / f"{MODEL_NAME}.pth"
PRETRAINED_WEIGHT_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/"
    "RealESRGAN_x4plus.pth"
)
AUTO_DOWNLOAD_PRETRAINED_WEIGHT = True

SHOT_COUNTS_ENV = os.environ.get("STEP5B_SHOT_COUNTS", "").strip()
SHOT_COUNTS_TO_RUN = [int(value.strip()) for value in SHOT_COUNTS_ENV.split(",") if value.strip()] or [5, 10, 20]
SKIP_EXISTING_CHECKPOINTS = False

VAL_LR_DIR = DATA_DIR / "lr_x4" / "val"
VAL_HR_DIR = DATA_DIR / "hr" / "val"

SCALE = 4
CROP_SIZE_HR = 256
BATCH_SIZE = 1
NUM_WORKERS = 0 if sys.platform.startswith("win") else 2
PATCHES_PER_IMAGE = 48
NUM_EPOCHS = 10
LEARNING_RATE = 2e-6
WEIGHT_DECAY = 0.0
EDGE_LOSS_WEIGHT = 0.03
LPIPS_LOSS_WEIGHT = 0.02
GRAD_CLIP_NORM = 1.0

# Combined validation score. PSNR dominates numerically, so SSIM/LPIPS are scaled.
SSIM_SCORE_WEIGHT = 10.0
LPIPS_SCORE_WEIGHT = 10.0
SSIM_MAX_SIDE = 512
VAL_LOSS_MAX_SIDE = 256

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

for required_folder in [VAL_LR_DIR, VAL_HR_DIR]:
    if not required_folder.is_dir():
        raise FileNotFoundError(
            f"Missing required folder: {required_folder}\n"
            "Run Step 2, Step 3, and Step 4 first."
        )

if not PRETRAINED_WEIGHT_PATH.is_file():
    if not AUTO_DOWNLOAD_PRETRAINED_WEIGHT:
        raise FileNotFoundError(
            f"Missing pretrained weight file: {PRETRAINED_WEIGHT_PATH}\n"
            f"Official download URL: {PRETRAINED_WEIGHT_URL}"
        )
    print(f"Pretrained weight not found: {PRETRAINED_WEIGHT_PATH}", flush=True)
    print(f"Downloading from: {PRETRAINED_WEIGHT_URL}", flush=True)
    try:
        urlretrieve(PRETRAINED_WEIGHT_URL, PRETRAINED_WEIGHT_PATH)
    except Exception as exc:
        raise RuntimeError(
            "Automatic pretrained weight download failed.\n"
            f"Download manually from: {PRETRAINED_WEIGHT_URL}\n"
            f"And place it here: {PRETRAINED_WEIGHT_PATH}"
        ) from exc
    print(f"Downloaded pretrained weight to: {PRETRAINED_WEIGHT_PATH}", flush=True)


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
    _, _, height, width = pred.shape
    max_side = max(height, width)
    if max_side > SSIM_MAX_SIDE:
        scale_factor = SSIM_MAX_SIDE / max_side
        new_size = (max(8, int(height * scale_factor)), max(8, int(width * scale_factor)))
        pred = F.interpolate(pred, size=new_size, mode="bilinear", align_corners=False)
        target = F.interpolate(target, size=new_size, mode="bilinear", align_corners=False)

    pred_np = pred.squeeze(0).detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    target_np = target.squeeze(0).detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return float(ssim_metric(target_np, pred_np, channel_axis=2, data_range=1.0))


def resize_max_side(pred: torch.Tensor, target: torch.Tensor, max_side_limit: int) -> tuple[torch.Tensor, torch.Tensor]:
    _, _, height, width = pred.shape
    max_side = max(height, width)
    if max_side <= max_side_limit:
        return pred, target

    scale_factor = max_side_limit / max_side
    new_size = (max(8, int(height * scale_factor)), max(8, int(width * scale_factor)))
    pred_small = F.interpolate(pred, size=new_size, mode="bilinear", align_corners=False)
    target_small = F.interpolate(target, size=new_size, mode="bilinear", align_corners=False)
    return pred_small, target_small


def to_lpips_range(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.clamp(0.0, 1.0) * 2.0 - 1.0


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
# Cell 4: Dataset Classes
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
# Cell 5: Model and Losses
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
    print(f"Loading checkpoint: {checkpoint_path}", flush=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "params_ema" in checkpoint:
        state_dict = checkpoint["params_ema"]
        print("Loaded EMA parameters.")
    elif isinstance(checkpoint, dict) and "params" in checkpoint:
        state_dict = checkpoint["params"]
        print("Loaded standard parameters.")
    else:
        state_dict = checkpoint
        print("Loaded raw state dict.")

    model.load_state_dict(state_dict, strict=True)
    return model


pixel_loss_fn = CharbonnierLoss()
lpips_loss_fn = lpips.LPIPS(net="alex").to(DEVICE)
lpips_loss_fn.eval()
for param in lpips_loss_fn.parameters():
    param.requires_grad = False


def compute_edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(edge_map(pred), edge_map(target))


def compute_lpips_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return lpips_loss_fn(to_lpips_range(pred), to_lpips_range(target)).mean()


def compute_training_loss(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    pred_clamped = pred.clamp(0.0, 1.0)
    pixel_loss = pixel_loss_fn(pred_clamped, target)
    edge_loss = compute_edge_loss(pred_clamped, target)
    perceptual_loss = compute_lpips_loss(pred_clamped, target)
    total_loss = pixel_loss + EDGE_LOSS_WEIGHT * edge_loss + LPIPS_LOSS_WEIGHT * perceptual_loss
    return total_loss, {
        "pixel": pixel_loss.item(),
        "edge": edge_loss.item(),
        "lpips": perceptual_loss.item(),
    }


# =========================
# Cell 6: Validation Loop
# =========================
@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    total_lpips = 0.0

    for lr_tensor, hr_tensor, _ in loader:
        lr_tensor = lr_tensor.to(DEVICE, non_blocking=True)
        hr_tensor = hr_tensor.to(DEVICE, non_blocking=True)

        pred = model(lr_tensor).clamp(0.0, 1.0)
        pred_for_loss, hr_for_loss = resize_max_side(pred, hr_tensor, VAL_LOSS_MAX_SIDE)
        loss, _ = compute_training_loss(pred_for_loss, hr_for_loss)
        lpips_value = compute_lpips_loss(pred_for_loss, hr_for_loss).item()

        total_loss += loss.item()
        total_psnr += compute_psnr(pred, hr_tensor)
        total_ssim += compute_ssim(pred, hr_tensor)
        total_lpips += lpips_value

        del lr_tensor, hr_tensor, pred, pred_for_loss, hr_for_loss, loss
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    count = len(loader)
    avg_psnr = total_psnr / count
    avg_ssim = total_ssim / count
    avg_lpips = total_lpips / count
    combined_score = avg_psnr + SSIM_SCORE_WEIGHT * avg_ssim - LPIPS_SCORE_WEIGHT * avg_lpips

    return {
        "loss": total_loss / count,
        "psnr": avg_psnr,
        "ssim": avg_ssim,
        "lpips": avg_lpips,
        "combined_score": combined_score,
    }


# =========================
# Cell 7: Training Helper
# =========================
def train_one_shot_count(shot_count: int) -> dict[str, float | int | str]:
    few_shot_dir = DATA_DIR / "few_shot" / f"{shot_count}_shot"
    train_lr_dir = few_shot_dir / "lr"
    train_hr_dir = few_shot_dir / "hr"
    source_path = CHECKPOINT_DIR / f"realesrgan_x4_retrained_history_{shot_count}shot.pth"
    save_path = CHECKPOINT_DIR / f"realesrgan_x4_perceptual_from5r_{shot_count}shot.pth"

    print("=" * 70, flush=True)
    print(f"Starting Step 5B perceptual fine-tuning for {shot_count}-shot", flush=True)
    print(f"Starting from Step 5R checkpoint: {source_path}", flush=True)

    if save_path.is_file() and SKIP_EXISTING_CHECKPOINTS:
        print(f"Skipping {shot_count}-shot because checkpoint already exists: {save_path}", flush=True)
        return {
            "shot_count": shot_count,
            "status": "skipped_existing",
            "best_score": float("nan"),
            "best_val_psnr": float("nan"),
            "best_val_ssim": float("nan"),
            "best_val_lpips": float("nan"),
            "checkpoint": str(save_path),
        }

    for required_folder in [train_lr_dir, train_hr_dir]:
        if not required_folder.is_dir():
            raise FileNotFoundError(
                f"Missing required folder for {shot_count}-shot: {required_folder}\n"
                "Run Step 4 first so the few-shot folders exist."
            )
    if not source_path.is_file():
        raise FileNotFoundError(
            f"Missing Step 5R checkpoint for {shot_count}-shot: {source_path}\n"
            "Run Step 5R first so the retrained checkpoint exists."
        )

    generator = build_realesrgan_generator()
    generator = load_generator_checkpoint(generator, source_path)
    generator = generator.to(DEVICE)
    print(f"Step 5R generator loaded from: {source_path}", flush=True)

    train_dataset = FewShotPatchDataset(
        lr_dir=train_lr_dir,
        hr_dir=train_hr_dir,
        crop_size_hr=CROP_SIZE_HR,
        scale=SCALE,
        patches_per_image=PATCHES_PER_IMAGE,
    )
    val_dataset = PairedImageDataset(VAL_LR_DIR, VAL_HR_DIR)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )

    print(f"Training pairs: {len(collect_aligned_pairs(train_lr_dir, train_hr_dir))}", flush=True)
    print(f"Training patches per epoch: {len(train_dataset)}", flush=True)
    print(f"Validation pairs: {len(val_dataset)}", flush=True)
    print(
        "Loss weights: "
        f"pixel=1.0, edge={EDGE_LOSS_WEIGHT}, lpips={LPIPS_LOSS_WEIGHT}",
        flush=True,
    )

    optimizer = Adam(generator.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best_score = -float("inf")
    best_metrics = None
    history = []

    for epoch in range(1, NUM_EPOCHS + 1):
        generator.train()
        running_loss = 0.0
        total_batches = len(train_loader)

        for batch_index, (lr_batch, hr_batch) in enumerate(train_loader, start=1):
            lr_batch = lr_batch.to(DEVICE, non_blocking=True)
            hr_batch = hr_batch.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred = generator(lr_batch)
            loss, loss_parts = compute_training_loss(pred, hr_batch)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=GRAD_CLIP_NORM)
            optimizer.step()

            running_loss += loss.item()

            if batch_index <= 3 or batch_index == total_batches or batch_index % 25 == 0:
                print(
                    f"{shot_count}-shot perceptual | "
                    f"Epoch {epoch:02d}/{NUM_EPOCHS} "
                    f"batch {batch_index}/{total_batches} "
                    f"loss={loss.item():.6f} "
                    f"pixel={loss_parts['pixel']:.6f} "
                    f"edge={loss_parts['edge']:.6f} "
                    f"lpips={loss_parts['lpips']:.6f}",
                    flush=True,
                )

        avg_train_loss = running_loss / len(train_loader)
        val_metrics = validate(generator, val_loader)

        history.append(
            {
                "epoch": epoch,
                "train_loss": avg_train_loss,
                **val_metrics,
            }
        )

        print(
            f"{shot_count}-shot perceptual | "
            f"Epoch {epoch:02d}/{NUM_EPOCHS} | "
            f"train_loss={avg_train_loss:.6f} | "
            f"val_loss={val_metrics['loss']:.6f} | "
            f"val_psnr={val_metrics['psnr']:.4f} | "
            f"val_ssim={val_metrics['ssim']:.4f} | "
            f"val_lpips={val_metrics['lpips']:.4f} | "
            f"score={val_metrics['combined_score']:.4f}",
            flush=True,
        )

        if val_metrics["combined_score"] > best_score:
            best_score = val_metrics["combined_score"]
            best_metrics = copy.deepcopy(val_metrics)
            torch.save(copy.deepcopy(generator.state_dict()), save_path)
            print(f"Saved best perceptual checkpoint to: {save_path}", flush=True)

    if best_metrics is None:
        raise RuntimeError(f"No checkpoint was saved for {shot_count}-shot.")

    print(f"{shot_count}-shot perceptual fine-tuning completed.", flush=True)
    print(
        f"Best validation: "
        f"PSNR={best_metrics['psnr']:.4f}, "
        f"SSIM={best_metrics['ssim']:.4f}, "
        f"LPIPS={best_metrics['lpips']:.4f}, "
        f"score={best_metrics['combined_score']:.4f}",
        flush=True,
    )
    print(f"Saved checkpoint: {save_path}", flush=True)

    print(f"{shot_count}-shot perceptual history:", flush=True)
    for item in history:
        print(
            f"epoch={item['epoch']:02d}, "
            f"train_loss={item['train_loss']:.6f}, "
            f"val_psnr={item['psnr']:.4f}, "
            f"val_ssim={item['ssim']:.4f}, "
            f"val_lpips={item['lpips']:.4f}, "
            f"score={item['combined_score']:.4f}",
            flush=True,
        )

    del generator, optimizer, train_loader, val_loader, train_dataset, val_dataset
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "shot_count": shot_count,
        "status": "trained",
        "best_score": best_score,
        "best_val_psnr": best_metrics["psnr"],
        "best_val_ssim": best_metrics["ssim"],
        "best_val_lpips": best_metrics["lpips"],
        "checkpoint": str(save_path),
    }


# =========================
# Cell 8: Run Requested Shot Counts
# =========================
run_summaries = []
for shot_count in SHOT_COUNTS_TO_RUN:
    run_summaries.append(train_one_shot_count(shot_count))


# =========================
# Cell 9: Final Summary
# =========================
print("=" * 70)
print("Requested Step 5B perceptual fine-tuning runs completed.")
for summary in run_summaries:
    best_score = summary["best_score"]
    best_score_text = "N/A" if math.isnan(best_score) else f"{best_score:.4f}"
    psnr = summary["best_val_psnr"]
    ssim = summary["best_val_ssim"]
    lpips_value = summary["best_val_lpips"]
    psnr_text = "N/A" if math.isnan(psnr) else f"{psnr:.4f}"
    ssim_text = "N/A" if math.isnan(ssim) else f"{ssim:.4f}"
    lpips_text = "N/A" if math.isnan(lpips_value) else f"{lpips_value:.4f}"
    print(
        f"{summary['shot_count']}-shot | "
        f"status={summary['status']} | "
        f"best_score={best_score_text} | "
        f"val_psnr={psnr_text} | "
        f"val_ssim={ssim_text} | "
        f"val_lpips={lpips_text} | "
        f"checkpoint={summary['checkpoint']}"
    )

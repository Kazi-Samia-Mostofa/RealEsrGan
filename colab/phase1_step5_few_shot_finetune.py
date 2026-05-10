"""
Phase 1 - Step 5
Few-shot fine-tuning for the pretrained Real-ESRGAN generator.

This script fine-tunes only the generator for stability.
It uses aligned LR-HR image pairs from one few-shot subset.

How to use in Jupyter:
1. Open Jupyter from the project folder when possible.
2. If Jupyter was started from somewhere else, set `PROJECT_ROOT_OVERRIDE`.
3. Make sure Step 2, Step 3, and Step 4 already created the HR/LR folders.
4. Put the pretrained Real-ESRGAN weight file in `WEIGHTS_DIR`.
5. Then run the whole file in one cell.

Official model reference:
- RealESRGAN_x4plus.pth
- https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
"""

from pathlib import Path
from urllib.request import urlretrieve
import copy
import math
import random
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


# BasicSR 1.4.2 imports an older torchvision module path that newer
# torchvision versions no longer expose. Register a compatibility alias before
# importing BasicSR.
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
    raise RuntimeError("GPU is not enabled. Please turn on Colab GPU before training.")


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
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "RealESRGAN_x4plus"
PRETRAINED_WEIGHT_PATH = WEIGHTS_DIR / f"{MODEL_NAME}.pth"
PRETRAINED_WEIGHT_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/"
    "RealESRGAN_x4plus.pth"
)
AUTO_DOWNLOAD_PRETRAINED_WEIGHT = True

# Train the remaining research comparison checkpoints. Add 5 here only if you
# intentionally want to retrain the already-completed 5-shot model.
SHOT_COUNTS_TO_RUN = [10, 20]
SKIP_EXISTING_CHECKPOINTS = True

VAL_LR_DIR = DATA_DIR / "lr_x4" / "val"
VAL_HR_DIR = DATA_DIR / "hr" / "val"

SCALE = 4
CROP_SIZE_HR = 256
BATCH_SIZE = 2
NUM_WORKERS = 0 if sys.platform.startswith("win") else 2
PATCHES_PER_IMAGE = 64
NUM_EPOCHS = 20
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.0
EDGE_LOSS_WEIGHT = 0.05
GRAD_CLIP_NORM = 1.0

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

for required_folder in [VAL_LR_DIR, VAL_HR_DIR]:
    if not required_folder.is_dir():
        raise FileNotFoundError(
            f"Missing required folder: {required_folder}\n"
            "Run Step 2, Step 3, and Step 4 first so the validation folders exist."
        )

if not PRETRAINED_WEIGHT_PATH.is_file():
    if not AUTO_DOWNLOAD_PRETRAINED_WEIGHT:
        raise FileNotFoundError(
            f"Missing pretrained weight file: {PRETRAINED_WEIGHT_PATH}\n"
            "Put the pretrained Real-ESRGAN checkpoint in WEIGHTS_DIR before running Step 5.\n"
            f"Official download URL: {PRETRAINED_WEIGHT_URL}"
        )

    print(f"Pretrained weight not found: {PRETRAINED_WEIGHT_PATH}", flush=True)
    print(f"Downloading from: {PRETRAINED_WEIGHT_URL}", flush=True)
    try:
        urlretrieve(PRETRAINED_WEIGHT_URL, PRETRAINED_WEIGHT_PATH)
    except Exception as exc:
        raise RuntimeError(
            "Automatic pretrained weight download failed.\n"
            f"Download it manually from: {PRETRAINED_WEIGHT_URL}\n"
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
# Cell 5: Build and Load Pretrained Generator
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
    print(f"Loading pretrained checkpoint: {checkpoint_path}", flush=True)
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


# =========================
# Cell 6: Losses
# =========================
pixel_loss_fn = CharbonnierLoss()


def compute_edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(edge_map(pred), edge_map(target))


# =========================
# Cell 7: Validation Loop
# =========================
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

    avg_loss = total_loss / len(loader)
    avg_psnr = total_psnr / len(loader)
    return avg_loss, avg_psnr


# =========================
# Cell 8: Training Helper
# =========================
def train_one_shot_count(shot_count: int) -> dict[str, float | int | str]:
    few_shot_dir = DATA_DIR / "few_shot" / f"{shot_count}_shot"
    train_lr_dir = few_shot_dir / "lr"
    train_hr_dir = few_shot_dir / "hr"
    save_path = CHECKPOINT_DIR / f"realesrgan_x4_finetuned_{shot_count}shot.pth"

    print("=" * 70, flush=True)
    print(f"Starting Step 5 fine-tuning for {shot_count}-shot", flush=True)

    if save_path.is_file() and SKIP_EXISTING_CHECKPOINTS:
        print(f"Skipping {shot_count}-shot because checkpoint already exists: {save_path}", flush=True)
        return {
            "shot_count": shot_count,
            "status": "skipped_existing",
            "best_val_psnr": float("nan"),
            "checkpoint": str(save_path),
        }

    for required_folder in [train_lr_dir, train_hr_dir]:
        if not required_folder.is_dir():
            raise FileNotFoundError(
                f"Missing required folder for {shot_count}-shot: {required_folder}\n"
                "Run Step 4 first so the few-shot folders exist."
            )

    generator = build_realesrgan_generator()
    generator = load_generator_checkpoint(generator, PRETRAINED_WEIGHT_PATH)
    generator = generator.to(DEVICE)
    print(f"Pretrained generator loaded from: {PRETRAINED_WEIGHT_PATH}", flush=True)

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

    optimizer = Adam(generator.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best_val_psnr = -float("inf")
    best_state_dict = None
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

            pixel_loss = pixel_loss_fn(pred, hr_batch)
            edge_loss = compute_edge_loss(pred, hr_batch)
            loss = pixel_loss + EDGE_LOSS_WEIGHT * edge_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=GRAD_CLIP_NORM)
            optimizer.step()

            running_loss += loss.item()

            if batch_index <= 3 or batch_index == total_batches or batch_index % 25 == 0:
                print(
                    f"{shot_count}-shot | "
                    f"Epoch {epoch:02d}/{NUM_EPOCHS} "
                    f"batch {batch_index}/{total_batches} "
                    f"loss={loss.item():.6f}",
                    flush=True,
                )

        avg_train_loss = running_loss / len(train_loader)
        val_loss, val_psnr = validate(generator, val_loader)

        history.append(
            {
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "val_loss": val_loss,
                "val_psnr": val_psnr,
            }
        )

        print(
            f"{shot_count}-shot | "
            f"Epoch {epoch:02d}/{NUM_EPOCHS} | "
            f"train_loss={avg_train_loss:.6f} | "
            f"val_loss={val_loss:.6f} | "
            f"val_psnr={val_psnr:.4f}",
            flush=True,
        )

        if val_psnr > best_val_psnr:
            best_val_psnr = val_psnr
            best_state_dict = copy.deepcopy(generator.state_dict())
            torch.save(best_state_dict, save_path)
            print(f"Saved best checkpoint to: {save_path}", flush=True)

    print(f"{shot_count}-shot fine-tuning completed.", flush=True)
    print(f"Best validation PSNR: {best_val_psnr:.4f}", flush=True)
    print(f"Saved checkpoint: {save_path}", flush=True)

    print(f"{shot_count}-shot history:", flush=True)
    for item in history:
        print(
            f"epoch={item['epoch']:02d}, "
            f"train_loss={item['train_loss']:.6f}, "
            f"val_loss={item['val_loss']:.6f}, "
            f"val_psnr={item['val_psnr']:.4f}",
            flush=True,
        )

    del generator, optimizer, train_loader, val_loader, train_dataset, val_dataset
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "shot_count": shot_count,
        "status": "trained",
        "best_val_psnr": best_val_psnr,
        "checkpoint": str(save_path),
    }


# =========================
# Cell 9: Run Requested Shot Counts
# =========================
run_summaries = []
for shot_count in SHOT_COUNTS_TO_RUN:
    run_summaries.append(train_one_shot_count(shot_count))


# =========================
# Cell 10: Final Summary
# =========================
print("=" * 70)
print("Requested few-shot fine-tuning runs completed.")
for summary in run_summaries:
    best_psnr = summary["best_val_psnr"]
    best_psnr_text = "N/A" if math.isnan(best_psnr) else f"{best_psnr:.4f}"
    print(
        f"{summary['shot_count']}-shot | "
        f"status={summary['status']} | "
        f"best_val_psnr={best_psnr_text} | "
        f"checkpoint={summary['checkpoint']}"
    )

"""
Phase 1 - Step 3
Generate synthetic LR images from the HR train/val/test splits.

This script creates matching LR folders for supervised SR training.

How to use in Jupyter:
1. Open Jupyter from the project folder when possible.
2. If Jupyter was started from somewhere else, set `PROJECT_ROOT_OVERRIDE`.
3. Make sure Step 2 already created `data/hr/train`, `data/hr/val`, and `data/hr/test`.
4. Then run the whole file in one cell.
"""

from io import BytesIO
from pathlib import Path
import random
import shutil
import sys

import numpy as np
from PIL import Image, ImageFilter


# =========================
# Cell 1: Paths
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
HR_DIR = DATA_DIR / "hr"
LR_DIR = DATA_DIR / "lr_x4"

HR_TRAIN_DIR = HR_DIR / "train"
HR_VAL_DIR = HR_DIR / "val"
HR_TEST_DIR = HR_DIR / "test"

LR_TRAIN_DIR = LR_DIR / "train"
LR_VAL_DIR = LR_DIR / "val"
LR_TEST_DIR = LR_DIR / "test"

for folder in [LR_TRAIN_DIR, LR_VAL_DIR, LR_TEST_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

for required_folder in [HR_TRAIN_DIR, HR_VAL_DIR, HR_TEST_DIR]:
    if not required_folder.is_dir():
        raise FileNotFoundError(
            f"Missing HR split folder: {required_folder}\n"
            "Run Step 2 first so the HR train/val/test folders are created."
        )


# =========================
# Cell 2: Config
# =========================
SCALE_FACTOR = 4
RANDOM_SEED = 42

USE_BLUR = True
BLUR_RADIUS_RANGE = (0.2, 1.5)

USE_GAUSSIAN_NOISE = True
NOISE_STD_RANGE = (1.0, 8.0)

USE_JPEG_COMPRESSION = True
JPEG_QUALITY_RANGE = (60, 95)

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


# =========================
# Cell 3: Utility Helpers
# =========================
def clear_folder(folder: Path) -> None:
    print(f"Clearing folder: {folder}", flush=True)
    for item in folder.iterdir():
        if item.is_file():
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item)


def collect_image_paths(folder: Path) -> list[Path]:
    return sorted(
        [
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
        ]
    )


def apply_random_blur(image: Image.Image) -> Image.Image:
    if not USE_BLUR:
        return image
    radius = random.uniform(*BLUR_RADIUS_RANGE)
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


def apply_random_noise(image: Image.Image) -> Image.Image:
    if not USE_GAUSSIAN_NOISE:
        return image

    image_np = np.array(image).astype(np.float32)
    noise_std = random.uniform(*NOISE_STD_RANGE)
    noise = np.random.normal(0.0, noise_std, image_np.shape)
    noisy = np.clip(image_np + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)


def apply_random_jpeg_compression(image: Image.Image) -> Image.Image:
    if not USE_JPEG_COMPRESSION:
        return image

    quality = random.randint(*JPEG_QUALITY_RANGE)
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    compressed = Image.open(buffer).convert("RGB")
    return compressed


def make_lr_from_hr(hr_image: Image.Image, scale: int) -> Image.Image:
    hr_image = hr_image.convert("RGB")
    degraded = apply_random_blur(hr_image)
    degraded = apply_random_noise(degraded)
    degraded = apply_random_jpeg_compression(degraded)

    width, height = degraded.size
    lr_width = max(1, width // scale)
    lr_height = max(1, height // scale)

    return degraded.resize((lr_width, lr_height), Image.BICUBIC)


def generate_lr_split(hr_folder: Path, lr_folder: Path, split_name: str) -> int:
    image_paths = collect_image_paths(hr_folder)
    if not image_paths:
        raise RuntimeError(
            f"No HR images found in {hr_folder}. "
            "Run Step 2 first or check the dataset paths."
        )

    generated_count = 0

    total_images = len(image_paths)
    print(f"{split_name}: generating {total_images} LR images from {hr_folder}", flush=True)

    for index, hr_path in enumerate(image_paths, start=1):
        with Image.open(hr_path) as hr_image:
            lr_image = make_lr_from_hr(hr_image, SCALE_FACTOR)

        output_path = lr_folder / hr_path.name
        lr_image.save(output_path)
        generated_count += 1

        if index <= 3 or index == total_images or index % 100 == 0:
            print(
                f"  {split_name}: generated {index}/{total_images} -> {output_path.name}",
                flush=True,
            )

    print(f"{split_name}: generated {generated_count} LR images -> {lr_folder}")
    return generated_count


# =========================
# Cell 4: Clean Old LR Folders
# =========================
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

for folder in [LR_TRAIN_DIR, LR_VAL_DIR, LR_TEST_DIR]:
    clear_folder(folder)


# =========================
# Cell 5: Generate LR Images
# =========================
train_count = generate_lr_split(HR_TRAIN_DIR, LR_TRAIN_DIR, "train")
val_count = generate_lr_split(HR_VAL_DIR, LR_VAL_DIR, "val")
test_count = generate_lr_split(HR_TEST_DIR, LR_TEST_DIR, "test")

print("Synthetic LR generation completed.")
print(f"Scale factor: x{SCALE_FACTOR}")
print(f"Total LR images: {train_count + val_count + test_count}")


# =========================
# Cell 6: Preview HR/LR Sizes
# =========================
sample_hr_paths = collect_image_paths(HR_TRAIN_DIR)[:3]

for hr_path in sample_hr_paths:
    lr_path = LR_TRAIN_DIR / hr_path.name
    with Image.open(hr_path) as hr_image, Image.open(lr_path) as lr_image:
        print(
            f"{hr_path.name}: HR={hr_image.size}, LR={lr_image.size}"
        )

"""
Phase 1 - Step 8
Create qualitative visual comparisons for the paper.

What this script does:
1. Loads held-out test LR-HR pairs.
2. Loads pretrained, 5-shot, 10-shot, and 20-shot Step 5B perceptual Real-ESRGAN models if available.
3. Generates side-by-side comparison figures:
   LR input, pretrained, 5-shot, 10-shot, 20-shot, HR ground truth.
4. Saves paper-ready PNG figures.

How to use in Jupyter:
1. Make sure Step 5B has produced the perceptual checkpoints you want to compare.
2. Run this whole file in one Jupyter cell.
3. Check the saved figures in:
   few_shot_realesrgan/comparison/visual_comparison_perceptual_from5r
"""

from pathlib import Path
import sys
import types

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import torch
import torchvision


# BasicSR 1.4.2 imports an older torchvision module path that newer
# torchvision versions no longer expose. Register a compatibility alias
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
# Cell 1: Device and Paths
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
WEIGHTS_DIR = ROOT_DIR / "weights"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
COMPARE_DIR = ROOT_DIR / "comparison"
VISUAL_DIR = COMPARE_DIR / "visual_comparison_perceptual_from5r"
VISUAL_DIR.mkdir(parents=True, exist_ok=True)

TEST_LR_DIR = DATA_DIR / "lr_x4" / "test"
TEST_HR_DIR = DATA_DIR / "hr" / "test"

SCALE = 4
VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# Change this if you want more/fewer figures.
NUM_IMAGES_TO_EXPORT = 6

# Select image indices from the sorted test set. None means first N images.
SELECTED_INDICES = None

MODEL_SPECS = [
    {
        "label": "Pretrained",
        "short_label": "pretrained",
        "checkpoint_path": WEIGHTS_DIR / "RealESRGAN_x4plus.pth",
        "required": True,
    },
    {
        "label": "5-shot perceptual",
        "short_label": "5shot_perceptual_from5r",
        "checkpoint_path": CHECKPOINT_DIR / "realesrgan_x4_perceptual_from5r_5shot.pth",
        "required": False,
    },
    {
        "label": "10-shot perceptual",
        "short_label": "10shot_perceptual_from5r",
        "checkpoint_path": CHECKPOINT_DIR / "realesrgan_x4_perceptual_from5r_10shot.pth",
        "required": False,
    },
    {
        "label": "20-shot perceptual",
        "short_label": "20shot_perceptual_from5r",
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
# Cell 2: Utility Helpers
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
    return torch.from_numpy(image_np).unsqueeze(0)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    tensor = torch.clamp(tensor.detach().cpu(), 0.0, 1.0)
    if tensor.ndim == 4:
        tensor = tensor[0]
    image_np = tensor.numpy()
    image_np = np.transpose(image_np, (1, 2, 0))
    image_np = (image_np * 255.0).round().astype(np.uint8)
    return Image.fromarray(image_np)


def safe_filename(name: str) -> str:
    return Path(name).stem.replace(" ", "_")


def get_font(size: int) -> ImageFont.ImageFont:
    for font_name in ["arial.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def resize_to_match(image: Image.Image, size: tuple[int, int], resample=Image.Resampling.BICUBIC) -> Image.Image:
    if image.size == size:
        return image
    return image.resize(size, resample=resample)


def make_comparison_grid(images: list[tuple[str, Image.Image]], output_path: Path) -> None:
    if not images:
        raise ValueError("No images were provided for the comparison grid.")

    target_size = images[-1][1].size
    normalized_images = [
        (label, resize_to_match(image.convert("RGB"), target_size))
        for label, image in images
    ]

    label_height = 42
    padding = 8
    border = 1
    panel_w, panel_h = target_size
    grid_w = len(normalized_images) * panel_w + (len(normalized_images) - 1) * padding
    grid_h = label_height + panel_h

    canvas = Image.new("RGB", (grid_w, grid_h), "white")
    draw = ImageDraw.Draw(canvas)
    font = get_font(20)

    x = 0
    for label, image in normalized_images:
        label_box = draw.textbbox((0, 0), label, font=font)
        label_w = label_box[2] - label_box[0]
        draw.text((x + (panel_w - label_w) // 2, 10), label, fill=(20, 20, 20), font=font)
        canvas.paste(image, (x, label_height))
        draw.rectangle(
            [x, label_height, x + panel_w - 1, label_height + panel_h - 1],
            outline=(180, 180, 180),
            width=border,
        )
        x += panel_w + padding

    canvas.save(output_path)


def make_zoom_grid(images: list[tuple[str, Image.Image]], output_path: Path) -> None:
    if not images:
        raise ValueError("No images were provided for the zoom grid.")

    target_size = images[-1][1].size
    crop_w = max(64, target_size[0] // 4)
    crop_h = max(64, target_size[1] // 4)
    left = max(0, (target_size[0] - crop_w) // 2)
    top = max(0, (target_size[1] - crop_h) // 2)
    crop_box = (left, top, left + crop_w, top + crop_h)
    zoom_size = (min(256, target_size[0]), min(256, target_size[1]))

    zoom_images = []
    for label, image in images:
        normalized = resize_to_match(image.convert("RGB"), target_size)
        crop = normalized.crop(crop_box).resize(zoom_size, Image.Resampling.NEAREST)
        zoom_images.append((label, crop))

    make_comparison_grid(zoom_images, output_path)


# =========================
# Cell 3: Model Helpers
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


def collect_available_model_specs() -> list[dict[str, object]]:
    available_specs = []
    for model_spec in MODEL_SPECS:
        checkpoint_path = model_spec["checkpoint_path"]
        if not checkpoint_path.is_file():
            if model_spec["required"]:
                raise FileNotFoundError(f"Missing required checkpoint: {checkpoint_path}")
            print(f"Skipping {model_spec['label']} because checkpoint was not found.")
            continue

        available_specs.append(model_spec)

    return available_specs


@torch.no_grad()
def run_model(model: torch.nn.Module, lr_image: Image.Image) -> Image.Image:
    lr_tensor = pil_to_tensor(lr_image.convert("RGB")).to(DEVICE)
    sr_tensor = torch.clamp(model(lr_tensor), 0.0, 1.0)
    sr_image = tensor_to_pil(sr_tensor)
    del lr_tensor, sr_tensor
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return sr_image


# =========================
# Cell 4: Generate Figures
# =========================
pairs = collect_aligned_pairs(TEST_LR_DIR, TEST_HR_DIR)
if not pairs:
    raise RuntimeError("No aligned LR-HR test pairs were found.")

if SELECTED_INDICES is None:
    selected_indices = list(range(min(NUM_IMAGES_TO_EXPORT, len(pairs))))
else:
    selected_indices = [index for index in SELECTED_INDICES if 0 <= index < len(pairs)]
    if not selected_indices:
        raise ValueError("SELECTED_INDICES did not contain any valid test image indices.")

model_specs = collect_available_model_specs()
print("-" * 70)
print(f"Selected test images: {selected_indices}")
print(f"Saving visual comparisons to: {VISUAL_DIR}")

saved_paths = []

for output_number, pair_index in enumerate(selected_indices, start=1):
    lr_path, hr_path = pairs[pair_index]
    print(f"[{output_number}/{len(selected_indices)}] Creating comparison for: {lr_path.name}")

    with Image.open(lr_path) as lr_img:
        lr_image = lr_img.convert("RGB")
    with Image.open(hr_path) as hr_img:
        hr_image = hr_img.convert("RGB")

    hr_size = hr_image.size
    lr_display = resize_to_match(lr_image, hr_size, resample=Image.Resampling.BICUBIC)

    comparison_images = [("LR", lr_display)]

    for model_spec in model_specs:
        model_label = model_spec["label"]
        short_label = model_spec["short_label"]
        checkpoint_path = model_spec["checkpoint_path"]

        print(f"  Running model: {model_label}")
        model = build_realesrgan_generator()
        model = load_generator_checkpoint(model, checkpoint_path)
        model = model.to(DEVICE)

        sr_image = run_model(model, lr_image)
        comparison_images.append((model_label, sr_image))

        sr_output_path = VISUAL_DIR / f"{output_number:02d}_{safe_filename(lr_path.name)}_{short_label}.png"
        sr_image.save(sr_output_path)

        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    comparison_images.append(("HR", hr_image))

    grid_path = VISUAL_DIR / f"{output_number:02d}_{safe_filename(lr_path.name)}_comparison.png"
    zoom_path = VISUAL_DIR / f"{output_number:02d}_{safe_filename(lr_path.name)}_zoom.png"

    make_comparison_grid(comparison_images, grid_path)
    make_zoom_grid(comparison_images, zoom_path)

    saved_paths.extend([grid_path, zoom_path])

print("-" * 70)
print("Visual comparison generation completed.")
for path in saved_paths:
    print(f"Saved: {path}")

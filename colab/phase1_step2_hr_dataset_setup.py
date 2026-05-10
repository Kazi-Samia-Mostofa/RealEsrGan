"""
Phase 1 - Step 2
Public HR dataset download and setup for Google Colab.

This version uses the official DIV2K HR dataset as the public source.

How to use in Jupyter:
1. Open Jupyter from the project folder when possible.
2. If Jupyter was started from somewhere else, set `PROJECT_ROOT_OVERRIDE`.
3. Put `DIV2K_train_HR.zip` and `DIV2K_valid_HR.zip` in `DOWNLOAD_DIR`
   or `MANUAL_ARCHIVE_DIR` before running this file.
4. Then run the whole file in one cell.
"""

from pathlib import Path
from urllib.request import urlretrieve
import math
import random
import shutil
import sys
import zipfile

from PIL import Image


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
DOWNLOAD_DIR = DATA_DIR / "downloads"
RAW_DIR = DATA_DIR / "raw_hr"
SPLIT_DIR = DATA_DIR / "hr"
TRAIN_DIR = SPLIT_DIR / "train"
VAL_DIR = SPLIT_DIR / "val"
TEST_DIR = SPLIT_DIR / "test"
MANUAL_ARCHIVE_DIR = ROOT_DIR / "manual_archives"

for folder in [DOWNLOAD_DIR, RAW_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR, MANUAL_ARCHIVE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# =========================
# Cell 2: Config
# =========================
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

MIN_WIDTH = 128
MIN_HEIGHT = 128
RANDOM_SEED = 42

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

DIV2K_URLS = {
    "DIV2K_train_HR.zip": "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
    "DIV2K_valid_HR.zip": "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",
}

# Set to True only when you want the script to download missing archives itself.
ALLOW_ONLINE_DOWNLOAD = False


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


def format_size(num_bytes: int) -> str:
    if num_bytes <= 0:
        return "0 B"

    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(num_bytes)
    unit_index = min(int(math.log(size, 1024)), len(units) - 1)
    scaled = size / (1024**unit_index)
    return f"{scaled:.1f} {units[unit_index]}"


def download_file(url: str, output_path: Path) -> Path:
    if output_path.exists():
        existing_size = output_path.stat().st_size
        print(
            f"Already downloaded: {output_path.name} ({format_size(existing_size)})",
            flush=True,
        )
        return output_path

    print(f"Downloading: {url}", flush=True)

    progress_state = {"last_percent": -1, "last_blocks": -1}

    def reporthook(block_count: int, block_size: int, total_size: int) -> None:
        downloaded = block_count * block_size

        if total_size > 0:
            downloaded = min(downloaded, total_size)
            percent = int(downloaded * 100 / total_size)
            if percent != progress_state["last_percent"] and (
                percent < 10 or percent % 5 == 0 or percent == 100
            ):
                progress_state["last_percent"] = percent
                print(
                    f"  {output_path.name}: {percent:3d}% "
                    f"({format_size(downloaded)} / {format_size(total_size)})",
                    flush=True,
                )
        else:
            if block_count != progress_state["last_blocks"] and block_count % 200 == 0:
                progress_state["last_blocks"] = block_count
                print(
                    f"  {output_path.name}: downloaded {format_size(downloaded)}",
                    flush=True,
                )

    urlretrieve(url, output_path, reporthook=reporthook)
    print(f"Saved to: {output_path} ({format_size(output_path.stat().st_size)})", flush=True)
    return output_path


def resolve_archive_path(archive_name: str, archive_url: str) -> Path:
    output_path = DOWNLOAD_DIR / archive_name
    manual_path = MANUAL_ARCHIVE_DIR / archive_name

    if output_path.exists():
        print(
            f"Using existing download: {output_path} ({format_size(output_path.stat().st_size)})",
            flush=True,
        )
        return output_path

    if manual_path.exists():
        print(
            f"Using manually provided archive: {manual_path} ({format_size(manual_path.stat().st_size)})",
            flush=True,
        )
        shutil.copy2(manual_path, output_path)
        print(f"Copied manual archive to: {output_path}", flush=True)
        return output_path

    if not ALLOW_ONLINE_DOWNLOAD:
        raise FileNotFoundError(
            f"Missing required archive: {archive_name}\n"
            f"Expected one of these paths:\n"
            f"  - {output_path}\n"
            f"  - {manual_path}\n"
            "Download the official DIV2K HR zip files first, then run this file again."
        )

    print(
        f"Archive not found locally for {archive_name}. "
        f"Looking in: {output_path} and {manual_path}",
        flush=True,
    )
    return download_file(archive_url, output_path)


def extract_zip(zip_path: Path, extract_dir: Path) -> None:
    target_folder = extract_dir / zip_path.stem
    if target_folder.exists():
        print(f"Already extracted: {target_folder}", flush=True)
        return

    print(f"Extracting: {zip_path.name}", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        members = zip_ref.infolist()
        total_members = len(members)
        print(f"  Files inside archive: {total_members}", flush=True)

        for index, member in enumerate(members, start=1):
            zip_ref.extract(member, extract_dir)
            if index <= 5 or index == total_members or index % 100 == 0:
                print(
                    f"  Extracted {index}/{total_members}: {member.filename}",
                    flush=True,
                )


def collect_image_paths(source_dir: Path) -> list[Path]:
    image_paths = []
    for path in source_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS:
            image_paths.append(path)
    return sorted(image_paths)


def is_valid_hr_image(image_path: Path, min_width: int, min_height: int) -> bool:
    try:
        with Image.open(image_path) as img:
            width, height = img.size
            return width >= min_width and height >= min_height
    except Exception:
        return False


def copy_images(image_paths: list[Path], destination_dir: Path, prefix: str) -> None:
    total_images = len(image_paths)
    print(f"Copying {total_images} images into {destination_dir}", flush=True)
    for index, image_path in enumerate(image_paths):
        new_name = f"{prefix}_{index:04d}{image_path.suffix.lower()}"
        shutil.copy2(image_path, destination_dir / new_name)
        if index < 3 or index + 1 == total_images or (index + 1) % 100 == 0:
            print(
                f"  Copied {index + 1}/{total_images}: {new_name}",
                flush=True,
            )


# =========================
# Cell 4: Clean Old Split Folders
# =========================
for folder in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    clear_folder(folder)


# =========================
# Cell 5: Download Official DIV2K HR Files
# =========================
downloaded_archives = []
for archive_name, archive_url in DIV2K_URLS.items():
    downloaded_archives.append(resolve_archive_path(archive_name, archive_url))


# =========================
# Cell 6: Extract Archives
# =========================
for archive_path in downloaded_archives:
    extract_zip(archive_path, RAW_DIR)

print(f"Extraction finished in: {RAW_DIR}", flush=True)


# =========================
# Cell 7: Collect and Validate HR Images
# =========================
all_images = collect_image_paths(RAW_DIR)
valid_images = [
    path for path in all_images if is_valid_hr_image(path, MIN_WIDTH, MIN_HEIGHT)
]

if len(valid_images) < 100:
    raise RuntimeError(
        f"Only {len(valid_images)} valid HR images found. "
        "The public dataset download may have failed."
    )

print(f"Found {len(all_images)} image files.")
print(f"Valid HR images: {len(valid_images)}")
print(f"Minimum allowed size: {MIN_WIDTH}x{MIN_HEIGHT}", flush=True)


# =========================
# Cell 8: Train/Val/Test Split
# =========================
random.seed(RANDOM_SEED)
random.shuffle(valid_images)

total_count = len(valid_images)
train_count = int(total_count * TRAIN_RATIO)
val_count = int(total_count * VAL_RATIO)
test_count = total_count - train_count - val_count

train_images = valid_images[:train_count]
val_images = valid_images[train_count:train_count + val_count]
test_images = valid_images[train_count + val_count:]

assert len(train_images) + len(val_images) + len(test_images) == total_count


# =========================
# Cell 9: Copy Images into Split Folders
# =========================
copy_images(train_images, TRAIN_DIR, "train")
copy_images(val_images, VAL_DIR, "val")
copy_images(test_images, TEST_DIR, "test")

print("Dataset split completed.")
print(f"Train images: {len(train_images)} -> {TRAIN_DIR}")
print(f"Val images: {len(val_images)} -> {VAL_DIR}")
print(f"Test images: {len(test_images)} -> {TEST_DIR}", flush=True)


# =========================
# Cell 10: Preview a Few HR Images
# =========================
for preview_path in train_images[:3]:
    with Image.open(preview_path) as img:
        print(f"{preview_path.name}: {img.size}")

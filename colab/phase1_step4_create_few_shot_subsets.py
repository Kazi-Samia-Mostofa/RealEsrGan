"""
Phase 1 - Step 4
Create aligned few-shot LR-HR subsets from the training split.

This script creates 5-shot, 10-shot, and 20-shot subsets by default.

How to use in Jupyter:
1. Open Jupyter from the project folder when possible.
2. If Jupyter was started from somewhere else, set `PROJECT_ROOT_OVERRIDE`.
3. Make sure Step 2 and Step 3 already created the HR and LR training folders.
4. Then run the whole file in one cell.
"""

from pathlib import Path
import random
import shutil
import sys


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

HR_TRAIN_DIR = DATA_DIR / "hr" / "train"
LR_TRAIN_DIR = DATA_DIR / "lr_x4" / "train"

FEW_SHOT_ROOT = DATA_DIR / "few_shot"

for required_folder in [HR_TRAIN_DIR, LR_TRAIN_DIR]:
    if not required_folder.is_dir():
        raise FileNotFoundError(
            f"Missing required folder: {required_folder}\n"
            "Run Step 2 and Step 3 first so the HR and LR training folders exist."
        )


# =========================
# Cell 2: Config
# =========================
SHOT_COUNTS = [5, 10, 20]
RANDOM_SEED = 42
VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


# =========================
# Cell 3: Utility Helpers
# =========================
def clear_folder(folder: Path) -> None:
    if not folder.exists():
        return
    print(f"Clearing folder: {folder}", flush=True)
    for item in folder.iterdir():
        if item.is_file():
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item)


def collect_image_names(folder: Path) -> list[str]:
    return sorted(
        [
            path.name
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
        ]
    )


def copy_subset_files(file_names: list[str], source_dir: Path, destination_dir: Path) -> None:
    destination_dir.mkdir(parents=True, exist_ok=True)
    clear_folder(destination_dir)

    total_files = len(file_names)
    print(f"Copying {total_files} files into {destination_dir}", flush=True)

    for index, file_name in enumerate(file_names, start=1):
        shutil.copy2(source_dir / file_name, destination_dir / file_name)
        if index <= 3 or index == total_files:
            print(
                f"  Copied {index}/{total_files}: {file_name}",
                flush=True,
            )


# =========================
# Cell 4: Check HR-LR Alignment
# =========================
hr_names = collect_image_names(HR_TRAIN_DIR)
lr_names = collect_image_names(LR_TRAIN_DIR)

if not hr_names:
    raise RuntimeError(f"No HR training images found in: {HR_TRAIN_DIR}")

if not lr_names:
    raise RuntimeError(f"No LR training images found in: {LR_TRAIN_DIR}")

if hr_names != lr_names:
    missing_in_lr = sorted(set(hr_names) - set(lr_names))
    missing_in_hr = sorted(set(lr_names) - set(hr_names))
    raise RuntimeError(
        "HR-LR filenames are not aligned.\n"
        f"Missing in LR: {missing_in_lr[:5]}\n"
        f"Missing in HR: {missing_in_hr[:5]}"
    )

print(f"Aligned training pairs found: {len(hr_names)}")


# =========================
# Cell 5: Sample Few-Shot Subsets
# =========================
random.seed(RANDOM_SEED)

for shot_count in SHOT_COUNTS:
    if shot_count > len(hr_names):
        raise ValueError(
            f"Requested {shot_count}-shot, but only {len(hr_names)} aligned pairs are available."
        )

    selected_names = sorted(random.sample(hr_names, shot_count))

    hr_subset_dir = FEW_SHOT_ROOT / f"{shot_count}_shot" / "hr"
    lr_subset_dir = FEW_SHOT_ROOT / f"{shot_count}_shot" / "lr"

    copy_subset_files(selected_names, HR_TRAIN_DIR, hr_subset_dir)
    copy_subset_files(selected_names, LR_TRAIN_DIR, lr_subset_dir)

    print(f"{shot_count}-shot subset created.")
    print(f"HR subset: {hr_subset_dir}")
    print(f"LR subset: {lr_subset_dir}")
    print(f"Example files: {selected_names[:3]}")


# =========================
# Cell 6: Final Summary
# =========================
print("Few-shot subset generation completed.")
for shot_count in SHOT_COUNTS:
    print(f"Ready: {FEW_SHOT_ROOT / f'{shot_count}_shot'}")

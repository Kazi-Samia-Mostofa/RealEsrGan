# Few-Shot Real-ESRGAN Research Scaffold

Current progress:

1. Phase 1, Step 1 completed: pretrained `RealESRGAN_x4plus` download/load script for Google Colab.
2. Phase 1, Step 2 completed: public DIV2K HR dataset download and train/val/test split script for Google Colab.
3. Phase 1, Step 3 completed: synthetic LR image generation script for Google Colab.
4. Phase 1, Step 4 completed: few-shot LR-HR subset creation script for Google Colab.
5. Phase 1, Step 5 completed: pretrained Real-ESRGAN generator few-shot fine-tuning script for Google Colab.
6. Phase 1, Step 6 completed: test-set evaluation script with PSNR, SSIM, and LPIPS for Google Colab.
7. Phase 2, Step 1 completed: shot-count comparison script for 5-shot, 10-shot, and 20-shot in Google Colab.

Files:

- [colab/phase1_step1_pretrained_realesrgan.py](/d:/converence/colab/phase1_step1_pretrained_realesrgan.py)
- [colab/phase1_step2_hr_dataset_setup.py](/d:/converence/colab/phase1_step2_hr_dataset_setup.py)
- [colab/phase1_step3_generate_synthetic_lr.py](/d:/converence/colab/phase1_step3_generate_synthetic_lr.py)
- [colab/phase1_step4_create_few_shot_subsets.py](/d:/converence/colab/phase1_step4_create_few_shot_subsets.py)
- [colab/phase1_step5_few_shot_finetune.py](/d:/converence/colab/phase1_step5_few_shot_finetune.py)
- [colab/phase1_step6_evaluate_on_test.py](/d:/converence/colab/phase1_step6_evaluate_on_test.py)
- [colab/phase2_step1_shot_comparison.py](/d:/converence/colab/phase2_step1_shot_comparison.py)

What this step does:

- installs the expected Real-ESRGAN Python dependencies in Colab
- downloads the official pretrained `RealESRGAN_x4plus.pth` weight
- builds the `RRDBNet` generator architecture
- loads the checkpoint into the generator
- wraps the model with `RealESRGANer` so it is ready for later inference/fine-tuning steps

Phase 1, Step 2 does:

- downloads the public `DIV2K_train_HR.zip` and `DIV2K_valid_HR.zip` archives
- extracts and validates HR images
- creates `train`, `val`, and `test` splits
- copies cleaned HR images into a consistent folder structure for the next steps

Phase 1, Step 3 does:

- reads HR images from the `train`, `val`, and `test` splits
- creates matching `LR` images with `x4` downsampling
- can add blur, gaussian noise, and JPEG compression before downsampling
- saves aligned LR images into a parallel folder structure for paired SR training

Phase 1, Step 4 does:

- checks that the training HR and LR filenames are perfectly aligned
- samples `5-shot`, `10-shot`, and `20-shot` paired subsets from the training split
- saves each subset into separate `hr` and `lr` folders for later fine-tuning

Phase 1, Step 5 does:

- loads the pretrained `RealESRGAN_x4plus` generator weights
- fine-tunes the generator on one selected few-shot subset such as `5-shot`
- uses a stable generator-only objective with pixel and edge losses
- validates on the held-out validation split and saves the best checkpoint by PSNR

Phase 1, Step 6 does:

- loads the saved fine-tuned checkpoint
- evaluates on the held-out `test` split
- reports `PSNR`, `SSIM`, and `LPIPS`
- saves per-image metrics and a few super-resolved sample outputs

Phase 2, Step 1 does:

- fine-tunes separate models for `5-shot`, `10-shot`, and `20-shot`
- evaluates each model on the same validation and test splits
- saves per-shot checkpoints and sample outputs
- writes one comparison CSV for direct shot-wise analysis

Official source references used for this step:

- Real-ESRGAN repository: https://github.com/xinntao/Real-ESRGAN
- Official pretrained weight release path: https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
- Official DIV2K HR dataset host: https://data.vision.ee.ethz.ch/cvl/DIV2K/

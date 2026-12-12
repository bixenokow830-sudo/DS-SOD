# DS-SOD

**Adapting SAM2 to Image-Matched MLLM Box Groups for Optical Remote Sensing Salient Object Detection**

[Paper (IEEEtran PDF)](paper/DS-SOD_IEEEtran_English.pdf) · [Model weights](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/guarded-v1) · [Reproduction guide](#check-the-archived-scores) · [中文复现说明](README.zh-CN.md)

[Eight metrics](reproduction/Table6_Verified.csv) · [Training and ablations](TRAINING.md)

During fine-tuning, DS-SOD can replace a simulated prompt group with the MLLM box group for the same image. Pixel masks supervise the model. At inference, SAM2.1 and a dense saliency branch predict four views. Lightweight gates use the aligned maps and branch responses to select bounded corrections.

| Official test set | Images | S-measure ↑ | Max F ↑ | Max E ↑ | MAE ↓ |
|---|---:|---:|---:|---:|---:|
| ORSSD | 200 | 0.950976 | 0.921840 | 0.982609 | 0.008056 |
| EORSSD | 600 | 0.936450 | 0.888060 | 0.968753 | 0.007169 |
| ORSI-4199 | 2,199 | 0.890949 | 0.889743 | 0.955554 | 0.026770 |

The shared **Guarded** configuration achieves a macro-average S-measure of **0.926125**. The published test prompt cache allows inference without API calls.

## Check the archived scores

```bash
git clone --branch guarded-v1 https://github.com/bixenokow830-sudo/DS-SOD.git
cd DS-SOD
python reproduction/check.py
```

The standard-library audit checks artifact digests, identifiers and split membership. It recomputes S and MAE from saved per-image scores and recomputes maximum and mean F and E from saved curves.

## Install

Use Linux, Python 3.11 and a CUDA GPU. Validation used RTX 3090, PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128, NumPy 2.4.6 and Pillow 12.3.0. Select PyTorch wheels compatible with your driver.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/facebookresearch/sam2.git sam2_repo
git -C sam2_repo checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
SAM2_BUILD_CUDA=0 python -m pip install -e ./sam2_repo
python -m pip install -r ds_sod/requirements.txt
mkdir -p sam2_repo/checkpoints
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt -o sam2_repo/checkpoints/sam2.1_hiera_base_plus.pt
echo 'a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5  sam2_repo/checkpoints/sam2.1_hiera_base_plus.pt' | sha256sum -c -
python ds_sod/scripts/download_weights.py
```

The downloader checks both task checkpoints by SHA-256. For a manual download, place averaged.pt and dense_fusion.pt from the release in weights/ and rerun the checker.

## Prepare official data

Obtain the datasets from their authors under their terms and retain original filenames, splits and resolutions. [ORSSD](https://li-chongyi.github.io/proj_optical_saliency.html) · [EORSSD](https://github.com/rmcong/DAFNet_TIP20) · [ORSI-4199](https://doi.org/10.1109/TGRS.2021.3101359).

```text
ORSSD/Image-test/        ORSSD/GT-test/
EORSSD/test-images/      EORSSD/test-labels/
ORSI-4199/Image-test/    ORSI-4199/GT-test/
```

Use the paths above relative to the repository root, or pass --root /path/to/data to reproduce.py. ORSI4199 is the internal identifier. Training paths are defined in the [frozen manifest](reproduction/manifest.json). Test annotations are only needed for score verification and evaluation.

## Reproduce predictions and all eight metrics

```bash
export CUDA_VISIBLE_DEVICES=0
python ds_sod/scripts/reproduce.py --limit 2 --verify --out runs/smoke
python ds_sod/scripts/reproduce.py --out runs/guarded
python ds_sod/scripts/evaluate_maps.py --predictions runs/guarded/ORSSD --ground-truth ORSSD/GT-test
python ds_sod/scripts/evaluate_maps.py --predictions runs/guarded/EORSSD --ground-truth EORSSD/test-labels
python ds_sod/scripts/evaluate_maps.py --predictions runs/guarded/ORSI4199 --ground-truth ORSI-4199/GT-test
```

Use a new output directory for each run. To run one dataset, add --dataset EORSSD. To evaluate the earlier ensemble, use --method ensemble and a separate output directory. Strict verification compares Guarded S and MAE at a tolerance of 1e-10. Numeric differences across GPU or library versions may stop strict verification. For an independent evaluation, export without --verify and compare the resulting metrics.

The evaluator uses paired grayscale PNGs. It scans 256 thresholds and averages image-level curves before taking maxima, following the MCCNet evaluation protocol. [Reference metrics](reproduction/Table6_Verified.csv) · [MCCNet toolkit](https://github.com/MathLee/MatlabEvaluationTools).

The release audit verified all 2,999 archived records. We reran all 200 ORSSD images with strict verification and reproduced all eight metrics. Earlier GPU smoke tests covered two images per dataset and one EORSSD optimization step. See the training guide for artifact coverage. Earlier manuscripts, experiment notes, and PDF exports are in the [experimental workspace archive](archive/experimental-workspace/).

SAM2 follows its upstream terms. The metric implementation includes the upstream PySODMetrics license. Please cite the corresponding paper and record the release tag and commit when reporting results. [SAM2](https://github.com/facebookresearch/sam2) · [PySODMetrics license](ds_sod/eval/LICENSE-PySODMetrics.txt).

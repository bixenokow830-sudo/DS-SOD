# DS-SOD

**Replacing entire sets of box prompts and refining saliency maps for salient object detection in remote sensing images**

遥感显著目标检测中的提示框整组替换与显著图修正

[Chinese manuscript · V25 · 12 pages](paper/DS-SOD_Chinese_Review.pdf) · [中文说明](README.zh-CN.md) · [论文导读](docs/REVIEW.zh-CN.md) · [Model weights](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/guarded-v1) · [Training](TRAINING.md) · [Citation](CITATION.md)

DS-SOD uses DeepSeek to locate salient objects in optical remote sensing images. A prompt-guided segmentation branch and a global saliency branch share a SAM 2.1 image encoder.

![DS-SOD training and inference, Figure 1](docs/assets/framework-zh.png)

[Figure 1 · Overview](paper/figures/fig01-framework.pdf) · [Figure 2 · Local refinement](paper/figures/fig02-adapter.pdf) · [Paper files](paper/README.md)

## What changes during training and inference

**Training · replacing entire sets of box prompts.** When valid predicted boxes are available, the training procedure can replace all simulated boxes for an image in one draw. The full ground-truth mask still provides supervision. With a replacement probability of 0.5, further fine-tuning improved Sα over simulated boxes alone in all six matched comparisons. The mean gains were 0.000332 on ORSI-4199 and 0.002397 on EORSSD. When models were retrained from pretrained weights and evaluated after full refinement, the mean difference was −0.000310. [Table 4, p. 8](paper/DS-SOD_Chinese_Review.pdf#page=8)

**Inference · refining the saliency map.** The model aligns predictions from four views. It uses prompt locations, agreement between the two branches and variation across views to refine the map. For each image it can recover foreground, suppress background, refine a region or keep the map unchanged. Refinement improved Sα and reduced MAE relative to each of the nine retrained models’ own four-view mean. [Tables 5–6, pp. 9–10](paper/DS-SOD_Chinese_Review.pdf#page=9)

## Main results

| Official test set | Images | Sα ↑ | Max F ↑ | Max E ↑ | MAE ↓ |
|---|---:|---:|---:|---:|---:|
| ORSSD | 200 | 0.950976 | 0.921840 | 0.982609 | 0.008056 |
| EORSSD | 600 | 0.936450 | 0.888060 | 0.968753 | 0.007169 |
| ORSI-4199 | 2,199 | 0.890949 | 0.889743 | 0.955554 | 0.026770 |

Across 2,999 test records, the main model reached **0.926125 Sα** and **0.013998 MAE** with equal weight per dataset. Compared with the four-view mean, Sα rose by 0.002147 and MAE fell by 0.000315. Initial fusion accounted for most of the Sα gain. Local refinement further reduced MAE.

The [eight metrics](reproduction/Table6_Verified.csv) for the main model appear in the `Guarded` rows. The filename predates [V25 Table 3, p. 7](paper/DS-SOD_Chinese_Review.pdf#page=7). [Table 5](paper/DS-SOD_Chinese_Review.pdf#page=9) compares fusion strategies under fixed prompts and segmentation weights.

## Check the archived scores

```bash
git clone --branch main https://github.com/bixenokow830-sudo/DS-SOD.git
cd DS-SOD
python reproduction/check.py
```

The paper cites [590f0f3](https://github.com/bixenokow830-sudo/DS-SOD/tree/590f0f371011c5e3d5518f18152d1f9269b5e76d) for inference code, cached prompts and archived scores. Use `main` for the V25 manuscript. Record the commit with `git rev-parse HEAD`. The audit covers the archived main benchmark. See [training coverage](TRAINING.md) for the scope of the original training scripts.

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

## Verification coverage

| Verification | Scope |
|---|---|
| CPU audit of archived outputs | All 2,999 official test records, including the archived scores and threshold curves |
| Fresh inference with all eight aggregate metrics verified | All 200 ORSSD test images |
| Sample inference checks | EORSSD and ORSI-4199 |
| Training smoke test | One EORSSD optimizer update |

For exact training and ablation replay coverage, see [TRAINING.md](TRAINING.md). The manuscript snapshot uses the same model artifacts as the original Guarded release.

SAM2 follows its upstream terms. The metric implementation includes the upstream PySODMetrics license. Project-wide reuse terms for DS-SOD remain to be confirmed. Please cite the corresponding paper and record the release tag and commit when reporting results. [SAM2](https://github.com/facebookresearch/sam2) · [PySODMetrics license](ds_sod/eval/LICENSE-PySODMetrics.txt).

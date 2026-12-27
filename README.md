# DS-SOD

**Replacing entire sets of box prompts and refining saliency maps for salient object detection in remote sensing images**

遥感显著目标检测中的提示框整组替换与显著图修正

[Paper](paper/DS-SOD_Chinese_Review.pdf) · [中文说明](README.zh-CN.md) · [Checkpoints](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/guarded-v1) · [Training](TRAINING.md) · [Reference metrics](reproduction/metrics.csv)

DS-SOD uses DeepSeek to locate salient objects in remote sensing images. During fine-tuning, the model can replace an entire set of simulated boxes with predicted boxes from the same image. At inference, the model combines four aligned views and uses prompt locations and branch predictions to refine the saliency map.

![Training and inference in DS-SOD](paper/framework.png)

## Main results

| Official test set | Images | Sα ↑ | Max F ↑ | Max E ↑ | MAE ↓ |
|---|---:|---:|---:|---:|---:|
| ORSSD | 200 | 0.950976 | 0.921840 | 0.982609 | 0.008056 |
| EORSSD | 600 | 0.936450 | 0.888060 | 0.968753 | 0.007169 |
| ORSI-4199 | 2,199 | 0.890949 | 0.889743 | 0.955554 | 0.026770 |

With equal weight per dataset, **Sα is 0.926125** and **MAE is 0.013998**. The full model corresponds to the `Guarded` rows in [metrics.csv](reproduction/metrics.csv). The paper reports all eight metrics in Table 3.

## Check the reference results

Use Python 3.11 and the standard library. This check needs no GPU, datasets, model downloads or API calls.

```bash
git clone --depth 1 https://github.com/bixenokow830-sudo/DS-SOD.git
cd DS-SOD
python reproduction/check.py
```

The script verifies file checksums, split membership and prompt coverage. It checks Sα, MAE and four threshold-based F and E metrics from saved scores and curves for 2,999 test images. To compute all eight metrics from predictions, follow the steps below.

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

The test prompts are included. No vision API key is required for inference. Use a fresh output folder for each run. The smoke test compares per-image Sα and MAE against the stored scores with a tolerance of 1e-10. For a full run, compare each dataset’s evaluation output with [metrics.csv](reproduction/metrics.csv). GPU and library versions may cause small numerical differences.

## Citation and dependencies

Please cite the paper title above and record the code commit (`git rev-parse HEAD`), dataset split and [checkpoint release](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/guarded-v1). The [training guide](TRAINING.md) describes which stages can be refitted. [SAM 2](https://github.com/facebookresearch/sam2) and the datasets have their own terms. See the [PySODMetrics license](ds_sod/eval/LICENSE-PySODMetrics.txt) for the metric implementation.

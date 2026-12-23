# DS-SOD

**Image-matched prompt groups for salient object detection in remote sensing**

同图提示框组适配的遥感显著目标检测

[Chinese manuscript · V2 · 14 pages](paper/DS-SOD_Chinese_Review.pdf) · [Download PDF](https://raw.githubusercontent.com/bixenokow830-sudo/DS-SOD/main/paper/DS-SOD_Chinese_Review.pdf) · [论文导读](docs/REVIEW.zh-CN.md) · [中文复现说明](README.zh-CN.md)

[Reproduction](#check-the-archived-scores) · [Model weights](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/guarded-v1) · [Training and ablations](TRAINING.md) · [MATLAB figures](reproduction/matlab/) · [Citation](CITATION.md)

DS-SOD adapts SAM2.1 to the boxes a multimodal large language model (MLLM) predicts for each image. During fine-tuning, DS-SOD replaces the entire simulated group with the same image’s predicted boxes with probability q. If no valid predicted group is available, it keeps the simulated group. Human masks provide pixel supervision. In the controlled experiment on EORSSD and ORSI-4199, a replacement probability of 0.5 improved Sα in all six matched-seed comparisons with simulation alone ([Table 5, p. 8](paper/DS-SOD_Chinese_Review.pdf#page=8)). Only 12.2% of the boxes in the matching pool were exchanged in the matched control, so the independent contribution of box co-occurrence remains uncertain ([Table 6, p. 9](paper/DS-SOD_Chinese_Review.pdf#page=9)).

## Method overview

![Figure 1. Image-matched prompt group replacement during training and four-view inference with bounded local correction](docs/assets/framework-zh.png)

*Figure 1 (p. 3).* EORSSD test image 1787 illustrates the training procedure only. The inference example uses ORSSD image 0071.

[Figure 1 · Pipeline](paper/figures/fig01-framework.pdf) · [Figure 2 · Group replacement, p. 4](paper/figures/fig02-group-replacement.pdf) · [Figure 3 · Final adapter, p. 5](paper/figures/fig03-adapter.pdf) · [600 dpi PNGs](docs/REVIEW.zh-CN.md#figures)

At inference, the model fuses prompt and dense predictions for the original image and three flips, then aligns and averages the four maps. Box locations, agreement between branches and disagreement across views guide local changes. The final gate selects one candidate for the entire image or keeps the risk-gated map.

## Direct decoding with identical prompts (Table 10)

The three methods below use the same cached MLLM prompts on the same official test images. The tuned decoder uses the task-adapted SAM2.1 checkpoint. Guarded also uses dense fusion, four-view aggregation, and bounded local correction.

| Official test set | Frozen SAM2.1 direct Sα ↑ | Tuned SAM2.1 direct Sα ↑ | DS-SOD Guarded Sα ↑ |
|---|---:|---:|---:|
| ORSSD | 0.780508 | 0.946212 | **0.950976** |
| EORSSD | 0.769858 | 0.931172 | **0.936450** |
| ORSI-4199 | 0.735119 | 0.890708 | **0.890949** |
| Macro-average | 0.761828 | 0.922698 | **0.926125** |

[Section 3.6, p. 10](paper/DS-SOD_Chinese_Review.pdf#page=10) describes the comparison. [Table 10, p. 11](paper/DS-SOD_Chinese_Review.pdf#page=11) reports MAE and dataset-level paired intervals for the Sα difference from frozen decoding. [Figure 6, p. 12](paper/DS-SOD_Chinese_Review.pdf#page=12) shows the example below.

![ORSSD 0071 with cached boxes, frozen direct decoding, four-view mean, Guarded output, and reference mask](docs/assets/direct-decoding-orssd-0071.png)

On this example, frozen direct decoding responds to a building inside a misplaced box. Guarded suppresses that response while retaining both salient objects. This example has the largest gain over the four-view mean on ORSSD. Most of the improvement occurred at the base fusion gate. The final step left the score unchanged. [Download seven examples](https://github.com/bixenokow830-sudo/DS-SOD/releases/download/manuscript-v1/DS-SOD-saliency-samples.zip) · [Representative cases across the score distribution](docs/assets/representative-predictions.png)

## Guarded benchmark results (Table 4)

| Official test set | Images | S-measure ↑ | Max F ↑ | Max E ↑ | MAE ↓ |
|---|---:|---:|---:|---:|---:|
| ORSSD | 200 | 0.950976 | 0.921840 | 0.982609 | 0.008056 |
| EORSSD | 600 | 0.936450 | 0.888060 | 0.968753 | 0.007169 |
| ORSI-4199 | 2,199 | 0.890949 | 0.889743 | 0.955554 | 0.026770 |

The shared **Guarded** configuration achieves a macro-average S-measure of **0.926125**. The published test prompt cache allows inference without API calls.

[All eight metrics](reproduction/Table6_Verified.csv) correspond to [Table 4, p. 8](paper/DS-SOD_Chinese_Review.pdf#page=8). The CSV retains its historical filename. The macro-average gives equal weight to each dataset.

## Where the gains come from

| Cumulative inference stage | Macro Sα ↑ | Change from previous stage |
|---|---:|---:|
| Four-view mean | 0.923978 | — |
| Base fusion gate | 0.925909 | +0.001930 |
| Risk gate | 0.926096 | +0.000188 |
| Guarded | 0.926125 | +0.000029 |

Changes use unrounded scores. The full correction adds **0.002147** over the four-view mean (paired 95% CI [0.000907, 0.003699]). Most of the gain comes from base fusion. The last step alone has a paired interval of [−0.000015, 0.000073], which includes zero. [Tables 11–12 and Figure 7, p. 12](paper/DS-SOD_Chinese_Review.pdf#page=12) · [Paired estimates](reproduction/matlab/output/paired_ci.csv)

In each dataset, mean Sα rose for images with multiple predicted boxes and fell for those with one. The groups contain 1,694 and 1,274 images respectively, with 31 images having no boxes. This post hoc comparison cannot establish that adding boxes improves performance. [Tables 13–14 and Figure 8, p. 13](paper/DS-SOD_Chinese_Review.pdf#page=13) · [Table 14 data](reproduction/box_groups.csv)

## Check the archived scores

```bash
git clone --branch main https://github.com/bixenokow830-sudo/DS-SOD.git
cd DS-SOD
python reproduction/check.py
```

The V2 manuscript and documentation are on `main`. Its code availability statement points to [590f0f3](https://github.com/bixenokow830-sudo/DS-SOD/tree/590f0f371011c5e3d5518f18152d1f9269b5e76d) for the experimental code and data. [manuscript-v1](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/manuscript-v1) preserves an earlier manuscript and code snapshot. Record the commit with `git rev-parse HEAD` for reproducibility.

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

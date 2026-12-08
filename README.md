# DS-SOD

**Adapting SAM2 to Image-Matched MLLM Box Groups for Optical Remote Sensing Salient Object Detection**

DS-SOD uses a multimodal language model (MLLM) to locate salient objects in optical remote-sensing images and SAM2.1 to produce pixel-level saliency maps. During training, DS-SOD can replace an image's simulated prompt group with the MLLM box group cached for that same image. Ground-truth masks supervise segmentation in both cases.

## Method

```mermaid
flowchart LR
    I[Remote-sensing image] --> A[MLLM identifies salient instances]
    A --> B[MLLM localizes instances]
    B --> C[Validated prompt group]
    I --> D[SAM2.1 image encoder]
    C --> E[Prompted mask decoder]
    D --> E
    D --> F[Dense saliency branch]
    E --> G[Gated fusion]
    F --> G
    G --> H[Four-view aggregation and boundary refinement]
    H --> J[Saliency map]
```

## Installation

Use Python 3.10+ and a CUDA-enabled PyTorch installation compatible with [SAM2](https://github.com/facebookresearch/sam2). Run commands from the repository root.

```bash
git clone https://github.com/bixenokow830-sudo/DS-SOD.git
cd DS-SOD
git clone https://github.com/facebookresearch/sam2.git sam2_repo
python -m pip install -e ./sam2_repo
python -m pip install -r ds_sod/requirements.txt
(cd sam2_repo/checkpoints && bash download_ckpts.sh)
```

The default model is SAM2.1 Hiera Base Plus. The [SAM2 checkpoint instructions](https://github.com/facebookresearch/sam2#download-checkpoints) also provide direct downloads.

## Data and prompt generation

Use the official ORSSD (200 test images), EORSSD (600) and ORSI-4199 (2,199) splits. Set the dataset paths in [default.yaml](ds_sod/configs/default.yaml). The manifest builder expects the directory names and layout shown there, with original training images. The training manifest records image and mask paths relative to the repository root.

The prompt generator makes two vision API calls per image. Set `DEEPSEEK_API_KEY` in your environment and configure a vision-capable model available to your account in `default.yaml`. To verify the pipeline without API calls, add `--dry_run --limit 2` and use separate output paths.

```bash
mkdir -p ds_sod/banks
python ds_sod/scripts/build_mask_bank.py --train --out ds_sod/banks/mask_bank_train.json --progress ds_sod/banks/train_progress.json
python ds_sod/scripts/bank_to_prompts.py --source ds_sod/banks/mask_bank_train.json --out ds_sod/banks/sam2_prompts_train.json
```

The generator's `--train` mode adds the training images to the default test images. The manifest and statistics commands below select training records explicitly. To generate a test-only prompt bank:

```bash
python ds_sod/scripts/build_mask_bank.py --out ds_sod/banks/mask_bank_test.json --progress ds_sod/banks/test_progress.json
python ds_sod/scripts/bank_to_prompts.py --source ds_sod/banks/mask_bank_test.json --out ds_sod/banks/sam2_prompts.json
```

## Training

1. Build the train/dev manifest and estimate the box error distribution from its training split.
2. Fine-tune SAM2.1 with mask supervision. Vary `--mllm_mix_ratio` across 0, 0.5, and 1 to compare simulated groups, mixed groups, and maximum use of available image-matched MLLM groups. The trainer falls back to simulated prompts when a usable MLLM group is unavailable.
3. See [the dense branch and fusion training code](ds_sod/scripts/train_eorssd_dense_fusion.py) for the multiscale saliency head and pixelwise gate. That experiment entry point expects prepared run artifacts.

```bash
python ds_sod/scripts/holdout_validation.py prepare --run runs/split --bank ds_sod/banks/sam2_prompts_train.json
python ds_sod/scripts/extract_prompt_stats.py --bank ds_sod/banks/sam2_prompts_train.json --manifest runs/split/manifest.json --manifest_split train --out ds_sod/banks/prompt_stats.json
mkdir -p runs/mixed
python ds_sod/scripts/train_backbone_stage.py --manifest runs/split/manifest.json --manifest_split train --manifest_datasets EORSSD --prompt_src real --prompt_stats ds_sod/banks/prompt_stats.json --mllm_bank ds_sod/banks/sam2_prompts_train.json --mllm_mix_ratio 0.5 --encoder_stages 1 --cand_rule score --loss bce_iou --n_pos 1 --n_neg 2 --epochs 8 --lr 0.00003 --encoder_lr 0.000003 --max_updates 600 --seed 42 --out runs/mixed/adapter.pt
```

This command illustrates a matched-group training run. Replaying the paper's exact experiment requires its frozen split, initial adapter, prompt bank, and fusion weights.

## Inference and evaluation

Supply a dataset's image directory, its cached prompt bank, your trained SAM2 adapter and the dense fusion checkpoint. Inference writes 8-bit grayscale saliency maps and uses no API calls.

```bash
python ds_sod/scripts/predict_four_views.py --dataset EORSSD --images EORSSD/test-images --prompts ds_sod/banks/sam2_prompts.json --adapter runs/mixed/adapter.pt --fusion path/to/dense_fusion.pt --out runs/maps
python ds_sod/scripts/evaluate_maps.py --predictions runs/maps --ground-truth EORSSD/test-labels
```

The evaluation command expects matching grayscale PNG filenames and spatial sizes. It reports Sα, MAE, and the maxima of the dataset-level F and E threshold curves. The F and E protocol follows the [MCCNet authors' evaluation toolkit](https://github.com/MathLee/MatlabEvaluationTools). The evaluator also works independently on saved maps with NumPy and Pillow.

## Code and artifacts

| Component | Entry point |
|---|---|
| Prompt generation | [build_mask_bank.py](ds_sod/scripts/build_mask_bank.py) |
| Matched-group SAM2.1 fine-tuning | [train_backbone_stage.py](ds_sod/scripts/train_backbone_stage.py) |
| Dense saliency and gate training | [train_eorssd_dense_fusion.py](ds_sod/scripts/train_eorssd_dense_fusion.py) |
| Four-view inference | [predict_four_views.py](ds_sod/scripts/predict_four_views.py) |
| Evaluation from saved maps | [evaluate_maps.py](ds_sod/scripts/evaluate_maps.py) |
| Archived manuscripts and experimental artifacts | [paper/](paper/) |

Datasets, cached prompts, and project-specific checkpoints are external inputs for this code release. The bundled metric implementation includes the [PySODMetrics license](ds_sod/eval/LICENSE-PySODMetrics.txt).

# Training and ablations

[V25 Table 4](paper/DS-SOD_Chinese_Review.pdf#page=8) separates further fine-tuning (a) from retraining with pretrained SAM 2.1 Base+ weights (b). The commands below cover the original further fine-tuning setup. They do not implement the full per-box control or the nine retraining runs. The historical `Table3_Ablation.csv` contains rounded values for a subset of the strategies.

The release starts from the task-adapted SAM2.1 checkpoint **weights/averaged.pt**. The same checkpoint initializes the prompt-source ablation and the released shared inference configuration. Use the official training data with the relative paths in reproduction/manifest.json.

## Image-matched box replacement

Each run changes only the replacement probability q for a fixed dataset and seed. The split and cached geometric prompts are included, along with the error distribution used to perturb reference boxes. Training uses full-image ground-truth masks.

```bash
dataset=EORSSD
stages=2
seed=42
q=0.50
python ds_sod/scripts/train_backbone_stage.py \
  --manifest reproduction/manifest.json --manifest_split train \
  --manifest_datasets "$dataset" --prompt_stats reproduction/train_prompt_stats.json \
  --prompt_src real --n_pos 1 --n_neg 2 --cand_rule score --loss bce_iou \
  --init_adapter weights/averaged.pt --encoder_stages "$stages" \
  --epochs 1 --lr 0.00003 --encoder_lr 0.000003 \
  --seed "$seed" --max_updates 600 \
  --mllm_bank reproduction/sam2_prompts_train.json --mllm_mix_ratio "$q" \
  --out "runs/ablation/${dataset}_s${seed}_q${q}.pt"
```

Use seeds 42, 43 and 44. At q=0, omit the two MLLM mixing flags. At q=1, predicted groups take priority when available. Use dataset=ORSI4199 and stages=1 for the other dataset. Set --max_updates 1 for a training smoke test.

Paper evaluation of the ablation interpolates 25% of the stage update for ORSI-4199 and 50% for EORSSD. Original evaluation code is in evaluate_fusion_view_consensus.py. The exact EORSSD ablation also uses its original tiled decoder and tile evaluation state. This package includes the frozen training inputs and [archived ablation scores](reproduction/Table3_Ablation.csv). It does not bundle all historical run state for that evaluator.

## Refit the fusion and gate stages

```bash
python ds_sod/scripts/refit.py dense
python ds_sod/scripts/refit.py ensemble
python ds_sod/scripts/refit.py risk
python ds_sod/scripts/refit.py guarded
```

These independent entry points write to runs/refit_STAGE. They use the released upstream weights and prerequisite gates for the selected stage. The run uses the frozen manifest and the 2,785-image screened subset for the later two gates. The published inference command reads the released frozen coefficients and weights. Full refits and exact replay of every historical training stage have not been validated in this package.

## Generate new prompts

For new data, use build_mask_bank.py and bank_to_prompts.py with the dataset layout and a supported vision endpoint in ds_sod/configs/default.yaml. Supply the API key through the environment. The paper replay uses frozen geometry because a new model version or a fresh call can change the boxes. The release stores geometric records, split IDs, learned coefficients and metrics. Obtain dataset pixels and original SAM2.1 weights from their respective sources.

## Additional experiments

The shared Guarded model and the three published test splits are the release's primary reproduction target.

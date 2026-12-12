"""Export the fixed DS-SOD test predictions without any MLLM calls."""
import argparse
from pathlib import Path
from PIL import Image
import torch
from evaluate_guarded_table import collect, decode, finish
from train_eorssd_dense_fusion import ROOT, DenseFusion, load_json, load_predictor, read, verify_view
from train_four_view_residual_adapter import frozen_models

DATA = ROOT / 'reproduction'
SETS = {'ORSSD': ('ORSSD/Image-test', 'ORSSD/GT-test'),
        'EORSSD': ('EORSSD/test-images', 'EORSSD/test-labels'),
        'ORSI4199': ('ORSI-4199/Image-test', 'ORSI-4199/GT-test')}


def policy(name):
    info = load_json(DATA / (name + '.json'))
    return info['selected']['margin'], frozen_models(info), info['selected']


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, default=ROOT / 'runs' / 'guarded')
    parser.add_argument('--weights', type=Path, default=ROOT / 'weights')
    parser.add_argument('--dataset', choices=list(SETS))
    parser.add_argument('--method', choices=['guarded', 'ensemble'], default='guarded')
    parser.add_argument('--limit', type=int, help='Positive smoke-test count per dataset')
    parser.add_argument('--verify', action='store_true', help='Check Guarded output against archived scores')
    args = parser.parse_args()
    if args.verify and args.method != 'guarded':
        parser.error('Verification requires guarded')
    if args.limit is not None and args.limit < 1:
        parser.error('Expected a positive limit')
    bank = load_json(DATA / 'sam2_prompts.json')['images']
    refs = load_json(DATA / 'scores.json') if args.verify else {}
    predictor = load_predictor('base_plus', args.weights / 'averaged.pt')
    predictor.model.eval().requires_grad_(False)
    state = torch.load(args.weights / 'dense_fusion.pt', map_location='cpu', weights_only=True)
    fusion = DenseFusion(state['channels']).eval().cuda().requires_grad_(False)
    fusion.load_state_dict(state['state_dict'])
    policies = tuple(policy(name) for name in ('reproducibility', 'risk_adapter', 'guarded_adapter'))
    for ds, (images, masks) in SETS.items():
        if args.dataset and ds != args.dataset:
            continue
        keys = sorted(k for k in bank if k.startswith(ds + '/'))[:args.limit]
        dest = args.out / ds
        dest.mkdir(parents=True, exist_ok=True)
        if not keys or any(dest.glob('*.png')):
            raise ValueError(f'Empty prompt set or nonempty output directory: {dest}')
        for i, key in enumerate(keys, 1):
            image = read(args.root / images / Path(key).name, 'RGB')
            features = collect(predictor, fusion, image, bank[key], return_views=True)
            pred = finish(image, decode(*features, policies, args.method))
            name = Path(key).stem + '.png'
            if args.verify:
                gt = read(args.root / masks / name, 'L')
                verify_view(pred, gt, refs[key]['selective_adapter'], key, args.method)
            Image.fromarray(pred).save(dest / name)
            if i == len(keys) or i % 50 == 0:
                print(ds, i, '/', len(keys), flush=True)


if __name__ == '__main__':
    main()

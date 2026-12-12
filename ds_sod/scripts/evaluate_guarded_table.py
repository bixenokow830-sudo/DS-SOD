from train_four_view_consensus_adapter import consensus_proposals

from train_four_view_guarded_adapter import propose

from train_four_view_risk_adapter import select

from evaluate_four_view_adapter_reproducibility import choose

from train_four_view_guarded_adapter import ORDER

from evaluate_four_view_adapter_reproducibility import predict

from train_four_view_selective_adapter import SHARPEN

from evaluate_fusion_view_consensus import refine_edges

from train_eorssd_dense_fusion import read

from train_four_view_prompt_adapter import collect

from train_eorssd_dense_fusion import ROOT

from torch.utils.flop_counter import FlopCounterMode

import time

import numpy as np

import torch

METHODS = ('ensemble', 'guarded')

def decode(inputs, base, views, policies, method):
    consensus, risk, guarded = policies
    if method == 'guarded':
        maps, _, features = propose(inputs, base, views, consensus[1:], risk)
        return maps[select(features, guarded, order=ORDER)]
    maps, _, features = consensus_proposals(inputs, base, views)
    margin, models, settings = consensus
    estimates = np.stack([np.mean([predict(features, m) for m in group], axis=0) for group in models])
    return maps[int(choose(estimates.mean(0)-settings['penalty']*estimates.std(0), margin))]

def finish(image, raw):
    return SHARPEN[refine_edges(image, raw, radius=2, spatial_sigma=1.5)]

def benchmark(rows, bank, predictor, fusion, policies):
    samples = [(read(ROOT/r['image_path'], 'RGB'), bank[r['id']]) for r in rows]
    params = sum(p.numel() for model in (predictor.model, fusion) for p in model.parameters())
    result = {}
    for method in METHODS:
        def forward(sample):
            image, record = sample
            args = collect(predictor, fusion, image, record, return_views=True)
            return finish(image, decode(*args, policies, method))

        for sample in samples[:3]:
            forward(sample)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for sample in samples:
            forward(sample)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        flops = []
        for sample in samples[:4]:
            with FlopCounterMode(display=False) as counter:
                forward(sample)
            flops.append(counter.get_total_flops()/1e9)
        coeffs = sum(w.size+b.size for _, groups, _ in policies[:1 if method=='ensemble' else 3]
                     for group in groups for _, _, w, b in group)
        result[method] = dict(fps=len(rows)/elapsed, seconds=elapsed, network_params=params,
                              gate_coefficients=coeffs, params_M=(params+coeffs)/1e6,
                              counted_GFLOPs=float(np.mean(flops)), flop_samples=flops)
    return dict(models=result, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                sample_ids=[r['id'] for r in rows], flop_ids=[r['id'] for r in rows[:4]])

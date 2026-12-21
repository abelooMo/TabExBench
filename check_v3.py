"""Offline audit of the two official TabPFN-3 presets before benchmarking."""
import numpy as np
import torch
from research_fm import path
from more_models import foundation
from seed_run import SEEDS


def verify(cat):
    role = 'classifier' if cat else 'regressor'
    default,ood = [torch.load(path(f'tabpfn-v3-{role}-v3_{suffix}.ckpt'),
                              weights_only=True,map_location='cpu')
                   for suffix in ('default','20260506_ood')]
    a,b = default['state_dict'],ood['state_dict']
    if a.keys()!=b.keys() or not all(torch.equal(v,b[k]) for k,v in a.items()):
        raise ValueError(f'{role} tensors differ')
    expected = {'v3':['squashing_scaler_default','quantile_uni'],
                'v3ood':['squashing_scaler_max10','none'] if cat else
                        ['quantile_uni_extrapolate','squashing_scaler_max10']}
    x = np.random.default_rng(42).normal(size=(60,4))
    for kind,presets in expected.items():
        for seed in SEEDS:
            model = next(iter(foundation(kind,cat,seed).values()))
            model.fit(x,np.arange(60)%3 if cat else x[:,0])
            actual = [e.preprocess_config.name for e in model.ensemble_configs_]
            if sorted(actual)!=sorted(presets*(1 if cat else 2)):
                raise ValueError((role,kind,seed,actual))
        print(role,kind,actual)


if __name__=='__main__':
    verify(True)
    verify(False)

"""Versioned local research models. Keep the v3 library separate from TabPFN v2."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from recent_fm import verified, Predictor


@lru_cache(None)
def path(name):
    return verified(name).resolve()


def build(kind,cat,seed):
    if kind in ('v3','v3ood'):
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        role = 'classifier' if cat else 'regressor'
        suffix = 'default' if kind=='v3' else '20260506_ood'
        file = path(f'tabpfn-v3-{role}-v3_{suffix}.ckpt')
        cls = TabPFNClassifier if cat else TabPFNRegressor
        label = 'TabPFN-3' if kind=='v3' else 'TabPFN-3 OOD'
        model = cls(model_path=file,device='cpu',random_state=seed,
                    n_estimators=2 if cat else 4,auto_scale_n_estimators=False)
        return {label:model}
    if kind=='limix':
        return {'LimiX-2M':limix(cat,seed)}
    if kind=='tabfm':
        model = tabfm(cat)
        model.seed = seed
        return {'TabFM 1.0':model}
    raise ValueError(kind)


@lru_cache(None)
def limix(cat,seed):
    # Direct backbone inference avoids fitting upstream transforms on query rows.
    from utils.loading import build_model
    state = torch.load(path('LimiX-2M.ckpt'),map_location='cpu',weights_only=True)
    net = build_model(dict(state['config'],mask_prediction=False))
    net.load_state_dict(state['state_dict'])
    net.eval()

    class Limix(Predictor):
        @torch.inference_mode()
        def infer(self,x):
            keep = self.x.amax(0)!=self.x.amin(0)
            order = np.random.default_rng(seed).permutation(int(keep.sum()))
            inputs = torch.cat([self.x,x])[:,keep][:,order]
            y = self.y.float()
            if not self.cat:
                mu,sigma = y.mean(),y.std(unbiased=False)
                y = (y-mu)/sigma
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                out = net(x=inputs[None],y=y[None],eval_pos=len(y),
                          task_type='cls' if self.cat else 'reg')[0]
            if self.cat:
                return (out[:,:self.classes]/0.9).softmax(-1)
            return out.flatten()*sigma+mu

    model = Limix()
    model.cat = cat
    return model


@lru_cache(maxsize=1)
def tabfm(cat):
    from sdm.models import TabFM
    from sdm.models.tabfm.ckpt import remap_ckpt
    from safetensors.torch import load_file
    from classification import ordered_probabilities

    class GoogleTabFM(Predictor):
        @torch.inference_mode()
        def infer(self,x):
            output = self.model(self.x,self.y[:,None],x,num_estimators=1,
                                generator=torch.Generator().manual_seed(self.seed))
            if self.cat:
                return ordered_probabilities(output.numerical,output.columns['numerical'],self.classes)
            return output.numerical.reshape(-1)

    model = GoogleTabFM()
    model.cat = cat
    task = 'classification' if cat else 'regression'
    weights = load_file(str(path('tabfm-'+task+'.safetensors')),device='cpu')
    model.model = TabFM(task=task,pretrained=False,device='meta')
    state = remap_ckpt(weights,is_classifier=cat)
    next(iter(model.model.models.values())).load_state_dict(state,assign=True)
    model.model.eval()
    return model

"""Local inference adapters for single-table foundation models."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from classification import ordered_probabilities

ROOT = Path('runs/newfm')


def verified(name):
    path = ROOT/name
    manifest = json.loads(Path('fm_weights.json').read_text())
    manifest.update(json.loads(Path('research_weights.json').read_text()))
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream,'sha256').hexdigest()
    if digest!=manifest[name]['sha256']:
        raise ValueError(name)
    return path


class Predictor:
    def fit(self,x,y):
        self.x = torch.as_tensor(x,dtype=torch.float32)
        self.y = torch.as_tensor(y,dtype=torch.long if self.cat else torch.float32)
        self.classes = len(np.unique(y))
        return self

    def predict_proba(self,x):
        p = self.infer(torch.as_tensor(x,dtype=torch.float32)).numpy()
        if p.shape!=(len(x),self.classes) or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-5):
            raise ValueError('Invalid probabilities')
        return p

    def predict(self,x):
        y = self.infer(torch.as_tensor(x,dtype=torch.float32)).numpy()
        if y.shape!=(len(x),) or not np.isfinite(y).all():
            raise ValueError('Invalid predictions')
        return y


class Kumo(Predictor):
    def __init__(self,cat,size):
        from sdm.models import KumoTabular
        self.cat = cat
        task = 'classification' if cat else 'regression'
        prefix = '' if size=='small' else size+'-'
        path = verified(prefix+('classifier.pt' if cat else 'regressor.pt'))
        self.model = KumoTabular(task=task,size=size,pretrained=False,device='cpu')
        state = torch.load(path,weights_only=True,map_location='cpu')
        state = {k.replace('.sdpa.query_scaling.', '.query_scaling.'):v for k,v in state.items()}
        next(iter(self.model.models.values())).load_state_dict(state)
        self.model.eval()

    @torch.inference_mode()
    def infer(self,x):
        output = self.model(self.x,self.y[:,None],x,num_estimators=1,
                            generator=torch.Generator().manual_seed(self.seed))
        if not self.cat:
            return output.numerical.mean(-1)
        # Kumo can permute its output columns even for a single estimator.
        return ordered_probabilities(output.numerical,output.columns['numerical'],self.classes)


@lru_cache(None)
def adapter(kind,cat):
    torch.set_num_threads(2)
    if kind=='mitra':
        return Mitra(cat)
    return Kumo(cat,{'kumo':'small','kumo_medium':'medium','kumo_large':'large'}[kind])


def models(kind,cat,seed):
    model = adapter(kind,cat)
    model.seed = seed
    labels = {'kumo':'Kumo Tabular Small','kumo_medium':'Kumo Tabular Medium','kumo_large':'Kumo Tabular Large','mitra':'Mitra-v2 ICL'}
    return {labels[kind]:model}


class Mitra(Predictor):
    """Frozen AutoGluon Tab2D. No feature/class permutation or random mirroring."""
    def __init__(self,cat):
        import sys
        from importlib.metadata import distribution
        from safetensors.torch import load_file
        # Only load the standalone Mitra torch modules from the tabular wheel.
        root = distribution('autogluon.tabular').locate_file('autogluon/tabular/models')
        sys.path.insert(0,str(root))
        try:
            from mitra._internal.models.tab2d import Tab2D
        finally:
            sys.path.pop(0)
        self.cat = cat
        name = 'classifier' if cat else 'regressor'
        params = dict(dim=512,dim_output=10 if cat else 1000,n_layers=12,n_heads=4,
                      task='CLASSIFICATION' if cat else 'REGRESSION')
        self.model = Tab2D(**params,use_pretrained_weights=False,path_to_weights='',device='cpu')
        self.model.load_state_dict(load_file(str(verified(name+'.safetensors'))))
        self.model.eval()

    @torch.inference_mode()
    def infer(self,x):
        keep = self.x.amax(0)!=self.x.amin(0)
        support,query = self.x[:,keep],x[:,keep]
        y = self.y
        if not self.cat:
            lo,hi = y.min(),y.max()
            bins = torch.linspace(-.5,1.5,1001)
            y = (torch.bucketize((y-lo)/(hi-lo),bins)-1).clamp(0,999)
        def mask(n):
            return torch.zeros(1,n,dtype=torch.bool)
        scores = self.model(support[None],y[None],query[None],mask(support.size(1)),
                            mask(len(y)),mask(len(x)))[0]
        if self.cat:
            return scores[:,:self.classes].softmax(-1)
        return lo+(hi-lo)*(bins[scores.argmax(-1)]+(bins[1]-bins[0])/2)


@lru_cache(None)
def orion(seed):
    from orion_msp import OrionMSPClassifier

    class FrozenOrion(OrionMSPClassifier):
        def _load_model(self):
            # Keep frozen parameters only. fit rebuilds all table transforms.
            if not hasattr(self,'model_'):
                super()._load_model()

        def predict_proba(self,x):
            # Use identical sparse attention draws on the query and clipped rows.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.random_state)
                p = super().predict_proba(x)
            if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-5):
                raise ValueError('Invalid Orion probabilities')
            return ordered_probabilities(p,self.classes_,len(self.classes_))

    return FrozenOrion(n_estimators=1,device='cpu',random_state=seed,use_amp=False,
                       model_path=verified('orion10.ckpt'),allow_auto_download=False)

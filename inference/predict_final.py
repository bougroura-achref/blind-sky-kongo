"""Final inference. Every test image is processed ON ITS OWN (batch of 1; the 8 views are rotations/flips of that
same image). No statistic is computed over the test set: the threshold and the kNN bank come from training data only.
  python src/predict_final.py --images test --csv test.csv --out submission.csv
"""
import os, sys, json, argparse
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
from PIL import Image
from safetensors.torch import load_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument('--images', default=os.path.join(ROOT, 'test'))
ap.add_argument('--csv', default=os.path.join(ROOT, 'test.csv')); ap.add_argument('--out', default=os.path.join(ROOT, 'submission', 'submission.csv'))
ap.add_argument('--weights', default=os.path.join(ROOT, 'model', 'weights'))
a = ap.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
cfg = json.load(open(os.path.join(a.weights, 'config.json')))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'shared'))
from mask_cache import galaxy_only               # per-image: keep the central galaxy, replace surrounding lights by sky


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = timm.create_model(cfg['arch'], pretrained=False, num_classes=0)
        with torch.no_grad():
            d = self.body.eval()(torch.zeros(1, 3, 64, 64)).shape[1]
        self.head = nn.Linear(d, len(cfg['classes']))

    def forward(self, x):
        f = self.body(x); return self.head(f), f


import multiview as MV
net = Net(); net.load_state_dict(load_file(os.path.join(a.weights, 'model.safetensors'))); net = net.to(dev).eval()
print('parameters', sum(p.numel() for p in net.parameters()))
BK = {k: v.to(dev) for k, v in load_file(os.path.join(a.weights, 'knn_bank.safetensors')).items()}; bank = BK['emb']
BKn = {k: v.cpu().numpy() for k, v in BK.items()}
MEAN = torch.tensor(cfg['mean'], device=dev).view(1, 3, 1, 1); STD = torch.tensor(cfg['std'], device=dev).view(1, 3, 1, 1)
ids = pd.read_csv(a.csv).id.values; labels = []; dists = []
with torch.no_grad():
    for i in ids:
        im = np.asarray(Image.open(os.path.join(a.images, f'{i}.jpg')).convert('RGB'))
        if cfg.get('galaxy_only'):
            im = galaxy_only(im)
        x = torch.from_numpy(im.copy())
        x = (x.to(dev).permute(2, 0, 1)[None].float() / 255 - MEAN) / STD
        lg, em = 0, 0
        for k in range(4):
            for fl in (False, True):
                v = torch.rot90(x, k, (2, 3)); v = v.flip(3) if fl else v
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev == 'cuda'):
                    l, e = net(v)
                lg = lg + l.float(); em = em + e.float()
        em = F.normalize(em / 8, dim=1)
        if cfg.get('score') == 'multiview_median':                                       # user's multi-view decision
            raw = np.asarray(Image.open(os.path.join(a.images, f'{i}.jpg')).convert('RGB'))[None]
            Lv, Ev = MV.embed_views(net, raw, crop=cfg.get('crop', 0))
            S = {'mu': BKn['class_mean'], 'P': BKn['precision'], 'lscale': BKn['lscale']}
            d = float(MV.combined(BKn, {v: MV.raw_score(S, BKn['emb'], Ev[v]) for v in MV.VIEWS}, cfg.get('w_maha', 0.5))[0])
            lg = torch.from_numpy(Lv['base'])
        elif cfg.get('score') == 'mahadens':
            dk, ik = torch.cdist(em, bank)[0].topk(cfg['k'], largest=False)
            dens = (dk.mean() / BK['lscale'][ik].mean()).item()                          # density-aware kNN
            diff = em[0][None] - BK['class_mean']
            maha = torch.einsum('ij,jk,ik->i', diff, BK['precision'], diff).min().item()  # Mahalanobis to nearest class
            pct = lambda ref, v: torch.searchsorted(ref, torch.tensor([v], device=dev), right=True).item() / len(ref)
            d = (pct(BK['ref_maha'], maha) + pct(BK['ref_dens'], dens)) / 2              # percentiles among held-out TRAIN images
        else:
            d = torch.cdist(em, bank).topk(cfg['k'], largest=False).values[0, -1].item()   # distance to k-th nearest training image
        dists.append(d)
        labels.append('unknown' if d > cfg['threshold'] else cfg['classes'][int(lg.argmax())])
pd.DataFrame({'id': ids, 'label': labels}).to_csv(a.out, index=False)
pd.DataFrame({'id': ids, 'knn_dist': dists}).to_csv(a.out.replace('.csv', '_dist.csv'), index=False)
print('wrote', a.out, pd.Series(labels).value_counts(normalize=True).round(3).to_dict())

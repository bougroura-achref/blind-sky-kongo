"""Multi-view decision (user's idea): every image, on its own, is seen in 5 views (original, galaxy-only, zoom-in,
smoothed, zoom-out; each with 8 rotations/flips). Each view's unknown score (Mahalanobis + density kNN against the
training bank) becomes a percentile among TRAINING images' scores for that same view; the final unknown score is the
MEDIAN of the 5 percentiles (a majority vote). The class comes from the original view.

Calibration for a model trained on all data (no held-out images): as in calib_full.py, fold models 0-2 give the
quantile of training-image (seen) combined scores that matches 14% rejection on held-out images; it is applied to the
full model.   python src/multiview.py --run tmart --export
"""
import os, sys, json, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mask_cache import galaxy_only

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
VIEWS = ['base', 'galaxy', 'zoom_in', 'smooth', 'zoom_out']


def zoom(x, s):
    th = torch.zeros(x.shape[0], 2, 3, device=x.device); th[:, 0, 0] = th[:, 1, 1] = 1 / s
    return F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode='reflection', align_corners=False)


def smooth(x):
    k = torch.tensor([1., 4., 6., 4., 1.], device=x.device); k = (k[:, None] * k[None]) / 256
    return F.conv2d(F.pad(x, (2, 2, 2, 2), mode='reflect'), k.view(1, 1, 5, 5).repeat(3, 1, 1, 1), groups=3)


class Net(nn.Module):
    def __init__(self, arch='convnext_atto.d2_in1k', nc=5):
        super().__init__()
        self.body = timm.create_model(arch, pretrained=False, num_classes=0)
        with torch.no_grad():
            d = self.body.eval()(torch.zeros(1, 3, 64, 64)).shape[1]
        self.head = nn.Linear(d, nc)

    def forward(self, x):
        f = self.body(x); return self.head(f), f


def crop_zoom(x, crop):
    """centre crop of `crop` px enlarged back to the input size (same as train_timm.py --crop)."""
    if not crop:
        return x
    o = (x.shape[-1] - crop) // 2
    return F.interpolate(x[..., o:o + crop, o:o + crop], size=x.shape[-2:], mode='bilinear', align_corners=False)


@torch.no_grad()
def embed_views(net, raw_u8, gal_u8=None, crop=0):
    """raw_u8: (B,H,W,3) uint8 images; gal_u8: their galaxy-only versions (computed per image if None).
    Returns logits[view] (B,5) and emb[view] (B,d) L2-normalised, 8 rotations/flips averaged."""
    if gal_u8 is None:
        gal_u8 = np.stack([galaxy_only(np.asarray(im)) for im in raw_u8])
    x0 = crop_zoom(torch.from_numpy(np.ascontiguousarray(raw_u8)).to(dev).permute(0, 3, 1, 2).float() / 255, crop)
    xg = crop_zoom(torch.from_numpy(np.ascontiguousarray(gal_u8)).to(dev).permute(0, 3, 1, 2).float() / 255, crop)
    src = {'base': x0, 'galaxy': xg, 'zoom_in': zoom(x0, 1.35), 'smooth': smooth(x0), 'zoom_out': zoom(x0, 0.85)}
    L, E = {}, {}
    for v in VIEWS:
        x = (src[v] - MEAN) / STD; lg, em = 0, 0
        for k in range(4):
            for fl in (False, True):
                t = torch.rot90(x, k, (2, 3)); t = t.flip(3) if fl else t
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev == 'cuda'):
                    l, e = net(t)
                lg = lg + l.float(); em = em + e.float()
        L[v] = (lg / 8).cpu().numpy(); E[v] = F.normalize(em / 8, dim=1).cpu().numpy()
    return L, E


def knn_idx(B, Q, k):
    out_d, out_i = [], []
    for s in range(0, len(Q), 2048):
        q = Q[s:s + 2048]; d2 = (q ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * q @ B.T
        i = np.argpartition(d2, k, 1)[:, :k]; dd = np.take_along_axis(d2, i, 1); o = np.argsort(dd, 1)
        out_d.append(np.sqrt(np.maximum(np.take_along_axis(dd, o, 1), 0))); out_i.append(np.take_along_axis(i, o, 1))
    return np.concatenate(out_d), np.concatenate(out_i)


def bank_stats(B, yb):
    mu = np.stack([B[yb == j].mean(0) for j in range(int(yb.max()) + 1)])
    P = np.linalg.pinv(np.cov((B - mu[yb]).T) + 1e-4 * np.eye(B.shape[1])).astype(np.float32)
    db, _ = knn_idx(B, B, 11); return dict(mu=mu.astype(np.float32), P=P, lscale=db[:, 1:].mean(1).astype(np.float32))


def raw_score(S, B, Q, self_idx=None):
    """Mahalanobis to nearest class mean, and density-aware kNN (10 nn). self_idx: bank row of each query image
    itself (training images), excluded from its own neighbours (leave-one-out)."""
    maha = np.min([np.einsum('ij,jk,ik->i', Q - m, S['P'], Q - m) for m in S['mu']], 0)
    n_self = 0 if self_idx is None else (self_idx.shape[1] if self_idx.ndim == 2 else 1)
    d, i = knn_idx(B, Q, 10 + n_self)
    if self_idx is None:
        d, i = d[:, :10], i[:, :10]
    else:                                   # drop the image itself (and its artifact copy in an augmented bank)
        si = self_idx.reshape(len(Q), -1); keep = ~(i[:, :, None] == si[:, None, :]).any(2)
        keep &= np.cumsum(keep, 1) <= 10
        d = d[keep].reshape(len(Q), 10); i = i[keep].reshape(len(Q), 10)
    return maha, d.mean(1) / S['lscale'][i].mean(1)


pct = lambda ref, x: np.searchsorted(ref, x, side='right') / len(ref)


def combined(refs, raws, w=0.5):
    """median over views of the weighted (Mahalanobis w, density 1-w) percentile, each among that view's training scores."""
    per = [w * pct(refs[f'{v}_maha'], raws[v][0]) + (1 - w) * pct(refs[f'{v}_dens'], raws[v][1]) for v in VIEWS]
    return np.median(per, 0)


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from common import ROOT, WORK, CLASSES
    ap = argparse.ArgumentParser(); ap.add_argument('--run', default='tmart'); ap.add_argument('--frr', type=float, default=0.14)
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2]); ap.add_argument('--export', action='store_true'); ap.add_argument('--w', type=float, default=0.5)
    ap.add_argument('--augbank', action='store_true'); ap.add_argument('--crop', type=int, default=0)   # bank += artifact copy of every training image (training images only)
    a = ap.parse_args()
    X = np.load(os.path.join(WORK, 'train_u8.npy'), mmap_mode='r'); XG = np.load(os.path.join(WORK, 'train_gal_u8.npy'), mmap_mode='r')

    def views_of(net, idx):
        Ls, Es = {v: [] for v in VIEWS}, {v: [] for v in VIEWS}
        for s in range(0, len(idx), 64):
            L, E = embed_views(net, X[idx[s:s + 64]], XG[idx[s:s + 64]], crop=a.crop)
            for v in VIEWS:
                Ls[v].append(L[v]); Es[v].append(E[v])
        return {v: np.concatenate(Ls[v]) for v in VIEWS}, {v: np.concatenate(Es[v]) for v in VIEWS}

    @torch.no_grad()
    def art_copies(net, idx):
        """base-view embedding (8 rotations/flips) of each training image with one synthetic artifact (training types,
        fixed seed): extra bank entries so dirty known galaxies find similar neighbours."""
        import math, types
        srcc = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train_timm.py'), encoding='utf-8').read()
        ns = {'torch': torch, 'math': math, 'dev': dev, 'a': types.SimpleNamespace(artifact=1.0, art_v2=False)}
        exec(srcc[srcc.index('def add_artifacts'):srcc.index('def augment')], ns)
        out = []
        for s in range(0, len(idx), 64):
            x = torch.from_numpy(np.ascontiguousarray(X[idx[s:s + 64]])).to(dev).permute(0, 3, 1, 2).float() / 255
            x = crop_zoom(x, a.crop); torch.manual_seed(7 + s); x = (ns['add_artifacts'](x) - MEAN) / STD; em = 0
            for k in range(4):
                for fl in (False, True):
                    t_ = torch.rot90(x, k, (2, 3)); t_ = t_.flip(3) if fl else t_
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev == 'cuda'):
                        em = em + net(t_)[1].float()
            out.append(F.normalize(em / 8, dim=1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    def model_refs(fold):
        R = dict(np.load(os.path.join(WORK, 'runs', a.run, f'fold{fold}.npz'), allow_pickle=True))
        sd = {k: v for k, v in torch.load(os.path.join(WORK, 'runs', a.run, f'fold{fold}.pt'), map_location='cpu').items() if k.startswith(('body.', 'head.'))}
        net = Net(); net.load_state_dict(sd); net = net.to(dev).eval()
        B = R['bank_emb'].astype(np.float32); bi = R['bank_idx']; yb = R['bank_y']; n = len(bi)
        if a.augbank:
            B = np.r_[B, art_copies(net, bi)]; yb = np.r_[yb, yb]
            selfi = np.stack([np.arange(n), np.arange(n) + n], 1)
        else:
            selfi = np.arange(n)
        S = bank_stats(B, yb)
        _, Eb = views_of(net, bi)
        raws = {v: raw_score(S, B, Eb[v].astype(np.float32), self_idx=selfi) for v in VIEWS}
        refs = {}
        for v in VIEWS:
            refs[f'{v}_maha'] = np.sort(raws[v][0]).astype(np.float32); refs[f'{v}_dens'] = np.sort(raws[v][1]).astype(np.float32)
        seen = combined(refs, raws, a.w)
        return R, net, B, S, refs, seen

    qs = []
    for f in a.folds:
        R, net, B, S, refs, seen = model_refs(f)
        _, Ev = views_of(net, R['val_idx'])
        val = combined(refs, {v: raw_score(S, B, Ev[v].astype(np.float32)) for v in VIEWS}, a.w)
        thr = np.quantile(val, 1 - a.frr); q = float(np.mean(seen <= thr)); qs.append(q)
        print(f'fold {f}: held-out rejection {a.frr} <=> seen quantile {q:.4f}', flush=True)
        np.savez(os.path.join(WORK, 'logs', f'mv_calib_{a.run}_fold{f}.npz'), seen=seen, val=val)   # other rates without recomputing
    q = float(np.mean(qs)); print('mean quantile', round(q, 4))
    if a.export:
        from safetensors.torch import save_file
        R, net, B, S, refs, seen = model_refs(-1)
        assert len(R['bank_idx']) == 10000 and len(B) == (20000 if a.augbank else 10000)
        thr = float(np.quantile(seen, q))
        np.savez(os.path.join(WORK, 'logs', f'mv_calib_{a.run}_full.npz'), seen=seen)
        sd = {k: v for k, v in torch.load(os.path.join(WORK, 'runs', a.run, 'fold-1.pt'), map_location='cpu').items() if k.startswith(('body.', 'head.'))}
        n = sum(v.numel() for v in sd.values()); assert n < 6_000_000
        wd = os.path.join(ROOT, 'model', 'weights'); os.makedirs(wd, exist_ok=True)
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x))
        save_file({k: v.float().contiguous() for k, v in sd.items()}, os.path.join(wd, 'model.safetensors'))
        save_file({'emb': t(B), 'lscale': t(S['lscale']), 'class_mean': t(S['mu']), 'precision': t(S['P']), **{k: t(v) for k, v in refs.items()}},
                  os.path.join(wd, 'knn_bank.safetensors'))
        cfg = dict(arch='convnext_atto.d2_in1k', classes=CLASSES, score='multiview_median', views=VIEWS, k=10, threshold=thr,
                   frr=a.frr, w_maha=a.w, augbank=a.augbank, crop=a.crop, seen_quantile=q, calib_folds=a.folds, n_params=int(n), source=f'work/runs/{a.run}/fold-1.pt (all 10,000 training images)',
                   mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        json.dump(cfg, open(os.path.join(wd, 'config.json'), 'w'), indent=1); print(cfg)

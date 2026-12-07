"""Pretrained timm backbone (public checkpoint, allowed by the challenge rules) fine-tuned on competition data only.
Same outputs as train_cnn.py so the same OOD/evaluation code works.
GPU-side augmentation, bf16 autocast, 8-view (rot90 x flip) TTA for logits and embeddings.
  python src/train_cnn.py --fold 0                      # main 5-class model, one fold
  python src/train_cnn.py --fold 0 --exclude deneb      # LOCO 4-class model
"""
import os, sys, time, math, argparse
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision, timm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'shared'))
from common import WORK, CLASSES, load_train

ap = argparse.ArgumentParser()
ap.add_argument('--fold', type=int, default=0)
ap.add_argument('--arch', default='convnext_atto.d2_in1k')
ap.add_argument('--drop_path', type=float, default=0.1)
ap.add_argument('--aux', default='none', choices=['none', 'simclr', 'supcon'])   # contrastive auxiliary loss (head dropped at inference)
ap.add_argument('--aux_w', type=float, default=0.5)
ap.add_argument('--tau', type=float, default=0.1)
ap.add_argument('--mixoe', type=float, default=0.0)   # share of each batch replaced by 2-class blends with a uniform ('none of them') target
ap.add_argument('--leaveout', type=float, default=0.0)   # weight of leave-out heads (Vyas et al. 2018); heads are training-only
ap.add_argument('--data', default='u8', choices=['u8', 'gal'])   # gal = galaxy-only images (src/mask_cache.py)
ap.add_argument('--artifact', type=float, default=0.0)
ap.add_argument('--art_v2', action='store_true')   # extra artifact types: spiky stars close to the galaxy, star groups, colour gradient   # share of training images given a synthetic artifact (trail / glare / star / faint)
ap.add_argument('--loss', default='ce', choices=['ce', 'ovr'])   # ovr: one sigmoid 'is it mine?' per class
ap.add_argument('--exclude', default=None)
ap.add_argument('--crop', type=int, default=0)        # centre crop of this size, enlarged back to 256 (galaxy seen bigger)
ap.add_argument('--ls', type=float, default=0.0)          # label smoothing
ap.add_argument('--strong', action='store_true')          # stronger geometry/photometry augmentation
ap.add_argument('--subk', type=int, default=0)        # sub-class head: each class split into subk clusters (training only)
ap.add_argument('--sub_w', type=float, default=0.5)
ap.add_argument('--sub_src', default='tmart')       # run whose embeddings define the clusters (same fold / hidden class)
ap.add_argument('--epochs', type=int, default=15)
ap.add_argument('--bs', type=int, default=96)
ap.add_argument('--lr', type=float, default=5e-4)
ap.add_argument('--wd', type=float, default=0.05)
ap.add_argument('--blur_p', type=float, default=0.2)
ap.add_argument('--name', default='tm')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--head', default='linear', choices=['linear', 'cosine'])   # cosine = normalised features/weights + additive angular margin
ap.add_argument('--margin', type=float, default=0.2)
ap.add_argument('--scale', type=float, default=16.0)
a = ap.parse_args()

# --- reproducibility record (rules: code, data/model versions, start/end timestamps) ---
import json, hashlib, datetime, platform
def _sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD = dict(script='src/train_timm.py', args=vars(a),
              start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
              code_sha256={'train_timm.py': _sha(os.path.abspath(__file__)), 'common.py': _sha(os.path.join(_ROOT, 'shared', 'common.py'))},
              data_sha256={f: _sha(os.path.join(_ROOT, f)) for f in ('train.csv', 'test.csv', 'work/folds.csv')},
              model=f'timm {a.arch} (public pretrained checkpoint), fine-tuned on competition data only', timm=timm.__version__,
              torch=torch.__version__, torchvision=torchvision.__version__, cuda=torch.version.cuda,
              gpu=torch.cuda.get_device_name(0), python=platform.python_version())

torch.manual_seed(a.seed); np.random.seed(a.seed)
torch.backends.cudnn.benchmark = True
dev = 'cuda'
tr = load_train(); y = tr.label.values
classes = [c for c in CLASSES if c != a.exclude]
bank = np.where((tr.fold != a.fold) & tr.label.isin(classes))[0]
val = np.where((tr.fold == a.fold) | (tr.label == a.exclude))[0] if a.exclude else np.where(tr.fold == a.fold)[0]
yb = np.array([classes.index(c) for c in y[bank]])

X = np.load(os.path.join(WORK, f'train_{a.data}.npy' if a.data == 'u8' else 'train_gal_u8.npy'))             # (N,256,256,3) uint8 in RAM, ~2 GB
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=torch.float32).view(1, 3, 1, 1)   # ImageNet stats of the checkpoint
STD = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=torch.float32).view(1, 3, 1, 1)


def to_gpu(arr, idx):
    x = torch.from_numpy(np.ascontiguousarray(arr[idx])).to(dev, non_blocking=True)
    return x.permute(0, 3, 1, 2).float().div_(255)


def gauss_blur(x, sigma):
    r = 3; t = torch.arange(-r, r + 1, device=dev, dtype=x.dtype)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2)); k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='reflect'), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode='reflect'), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)


def add_artifacts(x):
    """Synthetic imaging artifacts on a random share of the batch: satellite/aeroplane trail, scattered-light glare,
    bright foreground star, or a fainter (lower signal) version. The label does not change."""
    B, _, H, W = x.shape
    sel = torch.where(torch.rand(B, device=dev) < a.artifact)[0]
    if len(sel) == 0:
        return x
    kind = torch.randint(0, 7 if a.art_v2 else 4, (len(sel),), device=dev)
    yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=x.dtype), torch.arange(W, device=dev, dtype=x.dtype), indexing='ij')
    for i, k in zip(sel.tolist(), kind.tolist()):
        col = torch.rand(3, 1, 1, device=dev); col = col / col.max()
        if k in (0, 1) and torch.rand(1).item() < 0.6:   # real trails / glare in this data are often one saturated colour
            col = torch.eye(3, device=dev)[torch.randint(0, 3, (1,)).item()].view(3, 1, 1)
        if k == 0:                                     # straight trail across the image
            th = torch.rand(1, device=dev) * math.pi; px, py = torch.rand(2, device=dev) * W
            d = ((xx - px) * torch.sin(th) - (yy - py) * torch.cos(th)).abs()
            m = torch.exp(-d ** 2 / (2 * (0.6 + 1.5 * torch.rand(1, device=dev)) ** 2)) * (0.5 + 0.5 * torch.rand(1, device=dev))
            x[i] = x[i] + col * m
        elif k == 1:                                   # large glare from outside / near the edge
            cx, cy = (torch.rand(2, device=dev) * 1.6 - 0.3) * W; sg = 25 + 60 * torch.rand(1, device=dev)
            m = torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sg ** 2)) * (0.3 + 0.9 * torch.rand(1, device=dev))
            x[i] = x[i] + col * m
        elif k == 2:                                   # bright star with a halo, away from the centre
            r = 40 + 80 * torch.rand(1, device=dev); ang = torch.rand(1, device=dev) * 2 * math.pi
            cx, cy = W / 2 + r * torch.cos(ang), H / 2 + r * torch.sin(ang); sg = 1.5 + 3 * torch.rand(1, device=dev)
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            m = torch.exp(-d2 / (2 * sg ** 2)) + 0.15 * torch.exp(-d2 / (2 * (4 * sg) ** 2))
            x[i] = x[i] + col * m * (0.6 + 0.4 * torch.rand(1, device=dev))
        elif k == 4:                                   # bright star with diffraction spikes, can sit close to the galaxy
            r = 15 + 90 * torch.rand(1, device=dev); ang = torch.rand(1, device=dev) * 2 * math.pi
            cx, cy = W / 2 + r * torch.cos(ang), H / 2 + r * torch.sin(ang); sg = 1.5 + 2.5 * torch.rand(1, device=dev)
            dx, dy = xx - cx, yy - cy; d2 = dx ** 2 + dy ** 2; rot = torch.rand(1, device=dev) * math.pi / 2
            u, v = dx * torch.cos(rot) + dy * torch.sin(rot), -dx * torch.sin(rot) + dy * torch.cos(rot)
            spike = (torch.exp(-u ** 2 / 2) + torch.exp(-v ** 2 / 2)) * torch.exp(-d2.sqrt() / (10 + 30 * torch.rand(1, device=dev)))
            m = torch.exp(-d2 / (2 * sg ** 2)) + 0.2 * torch.exp(-d2 / (2 * (5 * sg) ** 2)) + 0.5 * spike
            x[i] = x[i] + col * m * (0.6 + 0.4 * torch.rand(1, device=dev))
        elif k == 5:                                   # group of 2-5 small stars
            for _ in range(int(torch.randint(2, 6, (1,)))):
                cx, cy = torch.rand(2, device=dev) * W; sg = 0.8 + 1.5 * torch.rand(1, device=dev)
                c2 = torch.rand(3, 1, 1, device=dev); c2 = c2 / c2.max()
                x[i] = x[i] + c2 * torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sg ** 2)) * (0.4 + 0.6 * torch.rand(1, device=dev))
        elif k == 6:                                   # smooth colour gradient in the background (scattered light, sky)
            th = torch.rand(1, device=dev) * 2 * math.pi
            g = ((xx - W / 2) * torch.cos(th) + (yy - H / 2) * torch.sin(th)) / W + 0.5
            x[i] = x[i] + col * g.clamp(0, 1) * (0.05 + 0.2 * torch.rand(1, device=dev))
        else:                                          # faint: less signal, more noise
            bg = x[i].flatten(1).median(1).values.view(3, 1, 1)
            x[i] = bg + (x[i] - bg) * (0.35 + 0.35 * torch.rand(1, device=dev)) + torch.randn_like(x[i]) * 0.02
    return x.clamp_(0, 1)


def crop_zoom(x):
    if a.crop <= 0:
        return x
    o = (x.shape[-1] - a.crop) // 2
    return F.interpolate(x[..., o:o + a.crop, o:o + a.crop], size=x.shape[-2:], mode='bilinear', align_corners=False)


def augment(x):
    B = x.shape[0]
    # label-preserving geometry: arbitrary rotation, random flip, small scale/shift (reflection padding = sky-like fill)
    ang = torch.rand(B, device=dev) * 2 * math.pi
    sc = 1 + (torch.rand(B, device=dev) * 2 - 1) * (0.25 if a.strong else 0.10)
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    th = torch.zeros(B, 2, 3, device=dev)
    th[:, 0, 0], th[:, 0, 1], th[:, 1, 0], th[:, 1, 1] = cos * flip, -sin, sin * flip, cos
    th[:, :, 2] = (torch.rand(B, 2, device=dev) * 2 - 1) * ((16 if a.strong else 8) / 128)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), mode='bilinear', padding_mode='reflection', align_corners=False)
    x = crop_zoom(x)
    # moderate photometric changes (no hue/per-channel changes: colour is informative)
    m = x.mean((1, 2, 3), keepdim=True)
    pr = 0.3 if a.strong else 0.15
    x = (x - m) * (1 - pr + 2 * pr * torch.rand(B, 1, 1, 1, device=dev)) + m
    x = x * (1 - pr + 2 * pr * torch.rand(B, 1, 1, 1, device=dev))
    # mild blur on a subset
    if a.blur_p > 0:
        sel = torch.rand(B, device=dev) < a.blur_p
        if sel.any():
            x[sel] = gauss_blur(x[sel], float(0.3 + 0.7 * torch.rand(1)))
    if a.artifact > 0:
        x = add_artifacts(x)
    # sensor-like noise, std up to ~3/255
    x = x + torch.randn_like(x) * (torch.rand(B, 1, 1, 1, device=dev) * (0.02 if a.strong else 0.012))
    return x.clamp_(0, 1)


class CosHead(nn.Module):
    """Cosine classifier: logits = s * cos(feature, class weight); during training the true class gets cos - m."""
    def __init__(self, d, nc, s, m):
        super().__init__()
        self.W = nn.Parameter(torch.randn(nc, d) * 0.01); self.s, self.m = s, m

    def forward(self, f, target=None):
        cos = F.normalize(f.float(), dim=1) @ F.normalize(self.W.float(), dim=1).T
        if target is not None:
            cos = cos - self.m * F.one_hot(target, cos.shape[1]).float()
        return self.s * cos


class Net(nn.Module):
    def __init__(self, nc):
        super().__init__()
        self.body = timm.create_model(a.arch, pretrained=True, num_classes=0, drop_path_rate=a.drop_path)
        with torch.no_grad():
            d = self.body.eval()(torch.zeros(1, 3, 64, 64)).shape[1]   # true output width (MobileNetV3 has a 1024-d conv head)
        self.body.train()
        self.head = CosHead(d, nc, a.scale, a.margin) if a.head == 'cosine' else nn.Linear(d, nc)
        K = nc
        self.lo = nn.ModuleList([nn.Linear(d, K - 1) for _ in range(K)]) if a.leaveout > 0 else None   # head j never knows class j (training only)
        self.proj = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 128)) if a.aux != 'none' else None   # training only
        self.sub = nn.Linear(d, nc * a.subk) if a.subk > 0 else None   # sub-class head, training only (keeps within-class detail)

    def forward(self, x, target=None):
        f = self.body(x)
        if a.head == 'cosine':
            return self.head(f, target), f
        return self.head(f), f


net = Net(len(classes)).to(dev).to(memory_format=torch.channels_last)
RECORD['n_params'] = sum(p.numel() for n_, p in net.named_parameters() if not n_.startswith(('proj.', 'lo.', 'sub.'))); print('params', RECORD['n_params'], flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
steps = a.epochs * (len(bank) // a.bs)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
crit = nn.CrossEntropyLoss(label_smoothing=a.ls) if a.loss == 'ce' else (lambda z, t: F.binary_cross_entropy_with_logits(z, F.one_hot(t, z.shape[1]).float()))
yb_t = torch.from_numpy(yb).to(dev)
if a.subk > 0:   # cluster each known class (embeddings of an earlier model trained on the SAME bank, so no hidden-class info)
    from sklearn.cluster import KMeans
    src = np.load(os.path.join(WORK, 'runs', a.sub_src + (f'_loco_{a.exclude}' if a.exclude else ''), f'fold{a.fold}.npz'))
    assert np.array_equal(src['bank_idx'], bank)
    sub = np.zeros(len(bank), int)
    for j in range(len(classes)):
        m = yb == j; sub[m] = j * a.subk + KMeans(a.subk, n_init=10, random_state=0).fit_predict(src['bank_emb'][m])
    sub_t = torch.from_numpy(sub).to(dev); print('sub-class sizes', np.bincount(sub), flush=True)


@torch.no_grad()
def infer(arr, idx, tta=True, bs=128):
    net.eval(); L, E = [], []
    for s in range(0, len(idx), bs):
        x = (crop_zoom(to_gpu(arr, idx[s:s + bs])) - MEAN) / STD
        lg, em = 0, 0
        views = [(k, f) for k in range(4) for f in (False, True)] if tta else [(0, False)]
        for k, f in views:
            v = torch.rot90(x, k, (2, 3)); v = v.flip(3) if f else v
            with torch.autocast('cuda', dtype=torch.bfloat16):
                l, e = net(v.contiguous(memory_format=torch.channels_last))
            lg = lg + l.float(); em = em + e.float()
        L.append((lg / len(views)).cpu()); E.append(F.normalize(em / len(views), dim=1).cpu())
    return torch.cat(L).numpy(), torch.cat(E).numpy()


def contrastive(z, yl):
    """NT-Xent over 2 views. simclr: positive = other view of the same image (keeps instance detail).
    supcon: positives = all images of the same class."""
    n = z.shape[0] // 2; sim = z @ z.T / a.tau
    sim = sim - 1e9 * torch.eye(2 * n, device=dev)
    ids = torch.arange(2 * n, device=dev) % n
    pos = (ids[:, None] == ids[None]) if a.aux == 'simclr' else (torch.cat([yl, yl])[:, None] == torch.cat([yl, yl])[None])
    pos = pos & ~torch.eye(2 * n, dtype=torch.bool, device=dev)
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    return -(logp * pos).sum(1).div(pos.sum(1)).mean()


t0 = time.time(); step = 0
for ep in range(a.epochs):
    net.train(); perm = np.random.permutation(len(bank)); tl = 0
    for s in range(0, len(perm) - a.bs + 1, a.bs):
        b = perm[s:s + a.bs]
        if a.mixoe > 0:
            x = augment(to_gpu(X, bank[b])); t = yb_t[b]
            nm = int(a.mixoe * len(b)); pr = torch.randperm(len(b), device=dev)[:nm]; pa = torch.randperm(len(b), device=dev)[:nm]
            ok = t[pr] != t[pa]                                          # blend only images of different classes
            lam = (0.3 + 0.4 * torch.rand(nm, 1, 1, 1, device=dev))
            xm = lam * x[pr] + (1 - lam) * x[pa]
            x = (torch.cat([x, xm[ok]]) - MEAN) / STD
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lg, _ = net(x.contiguous(memory_format=torch.channels_last))
            lg = lg.float(); n0 = len(b)
            loss = crit(lg[:n0], t) + (-(F.log_softmax(lg[n0:], 1)).mean(1)).sum() / n0   # uniform target for blends
        elif a.aux == 'none':
            x = (augment(to_gpu(X, bank[b])) - MEAN) / STD
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lg, f = net(x.contiguous(memory_format=torch.channels_last), yb_t[b])
                loss = crit(lg.float(), yb_t[b])
            if a.subk > 0:
                loss = loss + a.sub_w * F.cross_entropy(net.sub(f.float()), sub_t[b])
            if a.leaveout > 0:                         # leave-out heads: own classes -> CE, left-out class -> uniform ("not mine")
                t = yb_t[b]; lo_loss = 0
                for j, hd in enumerate(net.lo):
                    z = hd(f.float()); inn = t != j
                    tj = t[inn] - (t[inn] > j).long()
                    l_in = F.cross_entropy(z[inn], tj, reduction='sum') if inn.any() else 0
                    l_out = -(F.log_softmax(z[~inn], 1)).mean(1).sum() if (~inn).any() else 0
                    lo_loss = lo_loss + (l_in + l_out) / len(t)
                loss = loss + a.leaveout * lo_loss / len(net.lo)
        else:
            raw = to_gpu(X, bank[b]); x = (torch.cat([augment(raw), augment(raw.clone())]) - MEAN) / STD
            t2 = torch.cat([yb_t[b], yb_t[b]])
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lg, f = net(x.contiguous(memory_format=torch.channels_last), t2)
                z = F.normalize(net.proj(f).float(), dim=1)
            loss = crit(lg.float(), t2) + a.aux_w * contrastive(z, yb_t[b])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tl += loss.item(); step += 1
    if ep % 3 == 2 or ep == a.epochs - 1:
        kv = val[np.isin(y[val], classes)]
        if len(kv):
            lg, _ = infer(X, kv, tta=False)
            acc = (np.array(classes)[lg.argmax(1)] == y[kv]).mean()
        else:
            acc = float('nan')                                   # --fold -1: trained on all 10,000 images, no held-out set
        print(f'ep {ep + 1}/{a.epochs} loss {tl / (len(perm) // a.bs):.4f} val_acc {acc:.4f} t {time.time() - t0:.0f}s', flush=True)

name = a.name + (f'_loco_{a.exclude}' if a.exclude else '')
od = os.path.join(WORK, 'runs', name); os.makedirs(od, exist_ok=True)
torch.save(net.state_dict(), os.path.join(od, f'fold{a.fold}.pt'))
bl, be = infer(X, bank)
vl, ve = infer(X, val) if len(val) else (np.zeros((0, len(classes)), np.float32), np.zeros((0, be.shape[1]), np.float32))
del X
XT = np.load(os.path.join(WORK, 'test_u8.npy' if a.data == 'u8' else 'test_gal_u8.npy'))
tl_, te_ = infer(XT, np.arange(len(XT)))
np.savez(os.path.join(od, f'fold{a.fold}.npz'), classes=np.array(classes), bank_idx=bank, bank_y=yb, bank_emb=be,
         bank_logits=bl, val_idx=val, val_logits=vl, val_emb=ve, test_logits=tl_, test_emb=te_)
RECORD.update(run=name, fold=a.fold, end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
              outputs=[f'work/runs/{name}/fold{a.fold}.pt', f'work/runs/{name}/fold{a.fold}.npz'])
with open(os.path.join(WORK, 'logs', 'runs.jsonl'), 'a') as fh:
    fh.write(json.dumps(RECORD) + '\n')
print(f'saved {name} fold {a.fold}, total {time.time() - t0:.0f}s', flush=True)

"""Galaxy-only images (mentor: only the galaxy SHAPE matters; surrounding lights must not influence the decision).
For each image on its own: estimate sky level and noise from the border, find connected bright regions (smoothed image
> sky + K sigma), keep the region at the centre plus large extended regions close to it (a touching/companion galaxy is
part of the shape), and replace every other pixel by the sky colour. Stars, distant glare and trails not touching
the galaxy disappear. Writes work/{train,test}_gal_u8.npy.   python src/mask_cache.py [--k 2.0]
"""
import os, sys, argparse
import numpy as np
from scipy import ndimage
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from common import WORK



def galaxy_only(img, k=2.0, k_core=6.0):
    x = img.astype(np.float32); lum = x.mean(2); H, W = lum.shape
    b = 16; border = np.concatenate([lum[:b].ravel(), lum[-b:].ravel(), lum[:, :b].ravel(), lum[:, -b:].ravel()])
    bg = np.median(border); sig = 1.4826 * np.median(np.abs(border - bg)) + 1e-3
    bgc = np.array([np.median(np.concatenate([x[:b, :, c].ravel(), x[-b:, :, c].ravel(), x[:, :b, c].ravel(), x[:, -b:, c].ravel()])) for c in range(3)])
    sm = ndimage.gaussian_filter(lum, 1.5)
    low = sm > bg + k * sig                               # everything faintly above the sky
    cores, n = ndimage.label(sm > bg + k_core * sig)       # separate bright sources (galaxy core, stars, companions)
    cy, cx = H // 2, W // 2
    if n == 0:
        return img
    idx = range(1, n + 1)
    coms = ndimage.center_of_mass(np.ones_like(cores), cores, idx); areas = np.asarray(ndimage.sum(np.ones_like(cores), cores, idx))
    peaks = np.asarray(ndimage.maximum(sm, cores, idx))
    c = cores[cy - 6:cy + 7, cx - 6:cx + 7]; c = c[c > 0]
    main = np.bincount(c).argmax() if c.size else 1 + int(np.argmin([(yy - cy) ** 2 + (xx - cx) ** 2 for yy, xx in coms]))
    keep = np.zeros(n + 1, bool); keep[main] = True
    for j in idx:                                         # companion GALAXY: extended, diffuse (not a flat-topped star), near the centre
        if j == main or areas[j - 1] < max(80, 0.25 * areas[main - 1]):
            continue
        reg = sm[cores == j]; plateau = np.mean(reg > bg + 0.6 * (peaks[j - 1] - bg))
        if np.hypot(coms[j - 1][0] - cy, coms[j - 1][1] - cx) < 70 and plateau < 0.35:
            keep[j] = True
    # every faint pixel belongs to its nearest bright core; keep only pixels owned by kept cores
    _, (iy, ix) = ndimage.distance_transform_edt(cores == 0, return_indices=True)
    owner = cores[iy, ix]
    m = low & keep[owner]
    lab, _ = ndimage.label(m); cm = lab[cores == main]                # keep only the connected piece(s) holding kept cores
    keep_lab = np.unique(lab[np.isin(cores, np.where(keep)[0]) & (lab > 0)])
    m = np.isin(lab, keep_lab)
    m = ndimage.binary_dilation(m, iterations=3).astype(np.float32)
    m = ndimage.gaussian_filter(m, 1.5)
    out = bgc + (x - bgc) * m[..., None]
    return out.clip(0, 255).astype(np.uint8)


def work(args):
    src, i0, i1, k = args
    X = np.load(src, mmap_mode='r')
    return np.stack([galaxy_only(X[i], k) for i in range(i0, i1)])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--k', type=float, default=2.0); a = ap.parse_args()
    for split in ('train', 'test'):
        src = os.path.join(WORK, f'{split}_u8.npy'); N = len(np.load(src, mmap_mode='r'))
        chunks = [(src, i, min(i + 250, N), a.k) for i in range(0, N, 250)]
        with Pool(8) as p:
            out = np.concatenate(p.map(work, chunks))
        np.save(os.path.join(WORK, f'{split}_gal_u8.npy'), out); print(split, out.shape, flush=True)

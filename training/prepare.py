"""Phase 0: fixed stratified folds and a uint8 image cache (N,256,256,3) for fast GPU training."""
import os, sys
import numpy as np, pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'shared'))
from common import ROOT, WORK

os.makedirs(WORK, exist_ok=True)
tr = pd.read_csv(os.path.join(ROOT, 'train.csv'))
te = pd.read_csv(os.path.join(ROOT, 'test.csv'))

fp = os.path.join(WORK, 'folds.csv')
if not os.path.exists(fp):
    tr['fold'] = -1
    for f, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(tr.id, tr.label.astype(str))):
        tr.loc[v, 'fold'] = f
    tr[['id', 'fold']].to_csv(fp, index=False)
    print('wrote folds.csv')

for split, ids in [('train', tr.id), ('test', te.id)]:
    out = os.path.join(WORK, f'{split}_u8.npy')
    if os.path.exists(out):
        continue
    arr = np.lib.format.open_memmap(out, mode='w+', dtype=np.uint8, shape=(len(ids), 256, 256, 3))
    for k, i in enumerate(ids):
        arr[k] = np.asarray(Image.open(os.path.join(ROOT, split, f'{i}.jpg')).convert('RGB'))
    arr.flush(); del arr
    print('cached', split, len(ids))

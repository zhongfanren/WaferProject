"""Read the trusted original MIR-WM811K release only. See NOTICE.txt."""
from pathlib import Path
import hashlib
import sys
import zipfile
import numpy as np
import pandas as pd

def scalar(x):
    a = np.asarray(x).ravel()
    return str(a[0]).strip() if len(a) else ''

if __name__ == '__main__':
    archive = Path(sys.argv[1]) if len(sys.argv)>1 else Path('../../MIR-WM811K.zip')
    with zipfile.ZipFile(archive) as z:
        Path('data/MIR-WM811K-NOTICE.txt').write_bytes(z.read('MIR-WM811K/Python/readme.txt'))
        frame = pd.read_pickle(z.open('MIR-WM811K/Python/WM811K.pkl'))
    print(frame.columns,len(frame))
    labels = frame.failureType.map(scalar)
    lots = frame.lotName.map(scalar)
    print(labels.value_counts(),lots.nunique(),lots.head())
    names = ['Center','Donut','Edge-Loc','Edge-Ring','Loc','Near-full','Scratch','Random','none']
    ids = np.where(labels.isin(names))[0]
    assert len(ids)==172950
    lot = pd.factorize(lots.iloc[ids])[0]
    y = np.array([names.index(s) for s in labels.iloc[ids]],dtype=np.int8)
    x = np.empty((len(ids),40,40),dtype=np.uint8)
    for i,img in enumerate(frame.waferMap.iloc[ids]):
        h,w = img.shape
        x[i] = img[np.ix_(((np.arange(40)+.5)*h/40).astype(int),((np.arange(40)+.5)*w/40).astype(int))]
    print(len(np.unique(lot)),np.bincount(y),np.unique(x))
    np.savez('data/ijpr_wm.npz',x=x,y=y,lot=lot,ids=ids)


"""Entrenamiento placeholder para DBNet: espera datasets con mapas binarios GT.
Adapta a tus anotaciones (polígonos) y pérdida DB.
"""
import argparse, os
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
from pathlib import Path
from detector.models.dbnet import SimpleDBNet

class BinMapDataset(Dataset):
    def __init__(self, root):
        self.imgs = sorted((Path(root)/'images').glob('*.png'))
        self.gts = sorted((Path(root)/'gts').glob('*.png'))
        assert len(self.imgs)==len(self.gts)
    def __len__(self): return len(self.imgs)
    def __getitem__(self, i):
        img = cv2.imread(str(self.imgs[i]))[:,:,::-1]
        gt = cv2.imread(str(self.gts[i]), 0)
        img = cv2.resize(img, (1024, 768))
        gt = cv2.resize(gt, (1024//16, 768//16))  # acorde a stride
        img = (img/255.0).astype('float32').transpose(2,0,1)
        gt = (gt>127).astype('float32')[None, ...]
        return img, gt

ap = argparse.ArgumentParser()
ap.add_argument('--data_root', required=True)
ap.add_argument('--out', default='outputs/dbnet')
ap.add_argument('--epochs', type=int, default=50)
ap.add_argument('--batch', type=int, default=2)
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
model = SimpleDBNet()
opt = optim.AdamW(model.parameters(), lr=1e-3)
crit = nn.BCELoss()

dl = DataLoader(BinMapDataset(args.data_root), batch_size=args.batch, shuffle=True)

for epoch in range(1, args.epochs+1):
    model.train(); total=0; nb=0
    for img, gt in dl:
        p = model(img)
        loss = crit(p, gt)
        opt.zero_grad(); loss.backward(); opt.step()
        total += float(loss.item()); nb += 1
    print(f'Epoch {epoch} loss={total/max(1,nb):.4f}')
    torch.save(model.state_dict(), f'{args.out}/last.pt')

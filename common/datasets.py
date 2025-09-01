
from torch.utils.data import Dataset
from pathlib import Path
import cv2

from .transforms import resize_pad

class RecogTSVDataset(Dataset):
    def __init__(self, tsv_path, img_h=32, img_w=128, alphabet=None):
        self.samples = []
        for line in Path(tsv_path).read_text(encoding='utf-8').splitlines():
            p, txt = line.split('	', 1)
            self.samples.append((p, txt))
        self.img_h, self.img_w = img_h, img_w
        self.alphabet = alphabet or list(" "+'0123456789abcdefghijklmnopqrstuvwxyz')
        self.char2idx = {c:i for i,c in enumerate(self.alphabet)}
        self.blank = len(self.alphabet)

    def encode(self, s):
        return [self.char2idx.get(c, self.char2idx.get(' ')) for c in s]

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        p, txt = self.samples[i]
        img = cv2.imread(p)
        if img is None:
            raise FileNotFoundError(p)
        img = resize_pad(img, self.img_h, self.img_w)
        target = self.encode(txt)
        return img, target, len(target)

    @staticmethod
    def collate(batch):
        import numpy as np, torch
        imgs, targs, lens = zip(*batch)
        imgs = torch.from_numpy(np.stack(imgs))  # (B,1,H,W)
        flat = []
        for t in targs: flat += t
        targets = torch.tensor(flat, dtype=torch.long)
        tgt_lens = torch.tensor(lens, dtype=torch.long)
        return imgs, targets, tgt_lens

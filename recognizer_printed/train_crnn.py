
import argparse, os
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from recognizer_printed.models.crnn_ctc import CRNN
from common.datasets import RecogTSVDataset
from common.utils import load_alphabet
from common.metrics import cer

ap = argparse.ArgumentParser()
ap.add_argument('--train', required=True)
ap.add_argument('--val', required=True)
ap.add_argument('--alphabet', required=True)
ap.add_argument('--epochs', type=int, default=20)
ap.add_argument('--batch', type=int, default=64)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--img_h', type=int, default=32)
ap.add_argument('--img_w', type=int, default=128)
ap.add_argument('--out', default='outputs/crnn')
args = ap.parse_args()

alphabet = load_alphabet(args.alphabet)
num_classes = len(alphabet) + 1  # +1 blank CTC
os.makedirs(args.out, exist_ok=True)

train_ds = RecogTSVDataset(args.train, img_h=args.img_h, img_w=args.img_w, alphabet=alphabet)
val_ds = RecogTSVDataset(args.val, img_h=args.img_h, img_w=args.img_w, alphabet=alphabet)

train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2, collate_fn=RecogTSVDataset.collate)
val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=2, collate_fn=RecogTSVDataset.collate)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CRNN(num_classes).to(device)
criterion = nn.CTCLoss(blank=num_classes-1, zero_infinity=True)
opt = optim.AdamW(model.parameters(), lr=args.lr)

best = 1e9
for epoch in range(1, args.epochs+1):
    model.train(); total=0; nb=0
    for imgs, targets, tgt_lens in train_dl:
        imgs = imgs.to(device)
        targets = targets.to(device)
        tgt_lens = tgt_lens.to(device)
        log_probs = model(imgs)  # (T,B,C)
        T, B, C = log_probs.size()
        in_lens = torch.full((B,), T, dtype=torch.long, device=device)
        loss = criterion(log_probs, targets, in_lens, tgt_lens)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        total += float(loss.item()); nb += 1
    # Eval
    model.eval(); preds=[]; refs=[]
    with torch.no_grad():
        for imgs, targets, tgt_lens in val_dl:
            imgs = imgs.to(device)
            lp = model(imgs) # (T,B,C)
            pred_idx = lp.argmax(-1).permute(1,0)  # (B,T)
            # Greedy CTC decode
            for seq in pred_idx.cpu().numpy():
                s = []
                prev = -1
                for idx in seq:
                    if idx!=prev and idx!=num_classes-1:
                        s.append(alphabet[int(idx)])
                    prev = idx
                preds.append(''.join(s))
        # recover refs from val_ds
        for _, txt in val_ds.samples:
            refs.append(txt)
    c = cer(preds[:len(refs)], refs)
    avg = total/max(1,nb)
    print(f"Epoch {epoch}: loss={avg:.4f} CER={c:.4f}")
    torch.save({'model': model.state_dict(), 'alphabet': ''.join(alphabet)}, f"{args.out}/last.pt")
    if c < best:
        best = c
        torch.save({'model': model.state_dict(), 'alphabet': ''.join(alphabet)}, f"{args.out}/best.pt")
        print("* Mejor CER, guardado best.pt")

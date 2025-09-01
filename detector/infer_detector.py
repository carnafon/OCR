
import argparse, cv2, torch, numpy as np
from detector.models.dbnet import SimpleDBNet

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True)
ap.add_argument('--image', required=True)
args = ap.parse_args()

model = SimpleDBNet(); model.load_state_dict(torch.load(args.ckpt, map_location='cpu'))
model.eval()
img = cv2.imread(args.image)[:,:,::-1]
img_r = cv2.resize(img, (1024, 768))
inp = (img_r/255.0).astype('float32').transpose(2,0,1)[None,...]
p = model(torch.from_numpy(inp))
prob = p.detach().numpy()[0,0]
prob = cv2.resize(prob, (img.shape[1], img.shape[0]))
# Umbral + contornos (cajas aproximadas)
mask = (prob>0.3).astype('uint8')*255
cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
vis = img[:,:,::-1].copy()
for c in cnts:
    x,y,w,h = cv2.boundingRect(c)
    cv2.rectangle(vis, (x,y), (x+w,y+h), (0,255,0), 2)
cv2.imwrite('detected.png', vis)
print('Guardado detected.png')

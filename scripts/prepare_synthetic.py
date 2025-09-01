
"""Generador sintético (plantilla)
- Renderiza textos con fuentes del sistema
- Aplica augmentations (blur, ruido, compresión, warping)
- Guarda pares imagen+texto en TSV
"""
import os, sys, random, argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2

FALLBACK_FONTS = [
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
]

def render_text(text, font_path, size=32, pad=4):
    font = ImageFont.truetype(font_path, size)
    (w, h) = font.getsize(text)
    img = Image.new('L', (w+2*pad, h+2*pad), 255)
    draw = ImageDraw.Draw(img)
    draw.text((pad, pad), text, font=font, fill=0)
    return np.array(img)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--lexicon', nargs='+', help='archivos con palabras/frases')
    ap.add_argument('--n', type=int, default=1000)
    args = ap.parse_args()

    out = Path(args.out_dir); (out/'images').mkdir(parents=True, exist_ok=True)
    labels = []
    words = []
    if args.lexicon:
        for lx in args.lexicon:
            with open(lx, 'r', encoding='utf-8') as f:
                words += [w.strip() for w in f if w.strip()]
    else:
        words = ['Bilbao', 'Euskadi', 'València', 'l·l', 'acción', 'ñoño', 'atz', 'kale']

    fonts = [p for p in FALLBACK_FONTS if os.path.exists(p)]
    for i in range(args.n):
        text = random.choice(words)
        font = random.choice(fonts)
        arr = render_text(text, font, size=random.randint(24,36))
        # simple augmentations
        if random.random()<0.5:
            arr = cv2.GaussianBlur(arr, (3,3), 0)
        if random.random()<0.5:
            noise = np.random.normal(0, 10, arr.shape).astype(np.int16)
            arr = np.clip(arr.astype(np.int16)+noise, 0, 255).astype(np.uint8)
        img_path = out/'images'/f'{i:06d}.png'
        cv2.imwrite(str(img_path), arr)
        labels.append(f"{img_path}	{text}")
    with open(out/'labels.tsv', 'w', encoding='utf-8') as f:
        f.write('
'.join(labels))
    print(f"Generadas {len(labels)} muestras en {out}")

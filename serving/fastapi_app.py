
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.responses import JSONResponse
import onnxruntime as ort
import numpy as np
import cv2, io
from common.transforms import resize_pad
from common.utils import simple_printed_vs_handwritten_heuristic

app = FastAPI(title='OCR API (ES/EU/VAL)')
app.mount('/static', StaticFiles(directory='serving/static'), name='static')

# Carga ONNX si existen
sess_printed = None
sess_hand = None
try:
    sess_printed = ort.InferenceSession('serving/onnx/crnn.onnx', providers=['CPUExecutionProvider'])
except Exception:
    pass
try:
    sess_hand = ort.InferenceSession('serving/onnx/htr.onnx', providers=['CPUExecutionProvider'])
except Exception:
    pass

alphabet = open('config/alphabet_es_eu_val.txt','r',encoding='utf-8').read().replace('
','')

@app.post('/ocr')
async def ocr(file: UploadFile = File(...)):
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse({'error':'invalid image'}, status_code=400)
    # TODO: llamar detector -> crops. Por ahora, tratamos imagen completa.
    crop = img
    kind = simple_printed_vs_handwritten_heuristic(crop)
    if kind=='handwritten' and sess_hand is not None:
        h, w = 48, 192
        arr = resize_pad(crop, h, w)
        out = sess_hand.run(None, {'input': arr[None,...]})[0]  # (T,B=1,C)
    elif sess_printed is not None:
        h, w = 32, 128
        arr = resize_pad(crop, h, w)
        out = sess_printed.run(None, {'input': arr[None,...]})[0]
    else:
        return {'text': '', 'warning': 'Modelos ONNX no encontrados'}
    # Greedy decode CTC
    seq = out.argmax(-1)[:,0]
    blank = len(alphabet)
    s=[]; prev=-1
    for idx in seq:
        if idx!=prev and idx!=blank:
            s.append(alphabet[int(idx)])
        prev = int(idx)
    return {'text': ''.join(s), 'kind': kind}

@app.get('/', response_class=HTMLResponse)
async def root():
    return open('serving/static/index.html','r',encoding='utf-8').read()


@app.post('/ocr_lines')
async def ocr_lines(file: UploadFile = File(...)):
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse({'error':'invalid image'}, status_code=400)
    # Preproceso: gris + binarización + proyección horizontal para líneas
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (3,3), 0)
    th = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    # Cierre morfológico para unir caracteres en líneas
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (int(max(15, img.shape[1]*0.02)), 3))
    mor = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kern, iterations=1)
    # Segmentación por contornos de líneas
    cnts, _ = cv2.findContours(mor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        x,y,w,h = cv2.boundingRect(c)
        if h<12 or w<40: # filtra ruido
            continue
        boxes.append((y, x, y+h, x+w))
    boxes.sort()  # orden superior→inferior

    lines_text = []
    full_text = []
    for (y1,x1,y2,x2) in boxes:
        crop = img[y1:y2, x1:x2]
        kind = simple_printed_vs_handwritten_heuristic(crop)
        if kind=='handwritten' and sess_hand is not None:
            arr = resize_pad(crop, 48, 192)
            out = sess_hand.run(None, {'input': arr[None,...]})[0]
            blank = len(alphabet)
        elif sess_printed is not None:
            arr = resize_pad(crop, 32, 128)
            out = sess_printed.run(None, {'input': arr[None,...]})[0]
            blank = len(alphabet)
        else:
            continue
        seq = out.argmax(-1)[:,0]
        s=[]; prev=-1
        for idx in seq:
            if idx!=prev and idx!=blank:
                s.append(alphabet[int(idx)])
            prev = int(idx)
        txt = ''.join(s).strip()
        if txt:
            lines_text.append({'box':[int(x1),int(y1),int(x2),int(y2)], 'text': txt})
            full_text.append(txt)

    return {'lines': lines_text, 'full_text': '
'.join(full_text)}

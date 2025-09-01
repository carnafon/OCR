
import torch

def load_alphabet(path):
    alph = open(path, 'r', encoding='utf-8').read()
    alph = ''.join([c for c in alph.splitlines()])
    return list(alph)

class ConfidenceAverager:
    def __init__(self, k=5):
        self.k=k; self.buf=[]
    def update(self, x):
        self.buf.append(float(x)); self.buf=self.buf[-self.k:]
    def value(self):
        return sum(self.buf)/len(self.buf) if self.buf else 0.0

def simple_printed_vs_handwritten_heuristic(crop_img):
    """Placeholder: calcula densidad de bordes vs suavidad.
    Devuelve 'printed' o 'handwritten'. Sustituir por un clasificador.
    """
    import cv2, numpy as np
    g = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(g, 50, 150)
    density = edges.mean()/255.0
    return 'handwritten' if density>0.18 else 'printed'

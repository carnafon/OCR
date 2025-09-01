
import cv2
import numpy as np

def resize_pad(img, img_h, img_w):
    h, w = img.shape[:2]
    scale = img_h / h
    new_w = int(w * scale)
    new_w = max(1, new_w)
    img_resized = cv2.resize(img, (new_w, img_h), interpolation=cv2.INTER_LINEAR)
    if len(img_resized.shape)==2:
        img_resized = img_resized[..., None]
    if new_w < img_w:
        pad = np.full((img_h, img_w - new_w, img_resized.shape[2]), 255, dtype=img_resized.dtype)
        img_padded = np.concatenate([img_resized, pad], axis=1)
    else:
        img_padded = cv2.resize(img_resized, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    img_gray = img_padded
    if img_gray.ndim==3:
        img_gray = cv2.cvtColor(img_padded, cv2.COLOR_BGR2GRAY)
    img_norm = (img_gray/255.0).astype('float32')
    img_norm = img_norm[None, ...]  # (1,H,W)
    return img_norm

def deskew_and_binarize(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 31, 15)
    edges = cv2.Canny(bw, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=200)
    angle = 0.0
    if lines is not None:
        angles = [(theta - np.pi/2) for rho, theta in lines[:,0]]
        angle = (np.degrees(np.median(angles)))
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    bw_rot = cv2.adaptiveThreshold(rotated, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 31, 15)
    return bw_rot

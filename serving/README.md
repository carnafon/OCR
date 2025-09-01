
# Serving

- `fastapi_app.py`: API simple `/ocr` que acepta una imagen y devuelve texto.
- `onnx/`: coloca `crnn.onnx` (impreso) y `htr.onnx` (manuscrito) aquí.
- Para producción on‑prem: considera Triton Inference Server para batch y GPU.

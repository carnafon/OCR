
# OCR System (ES/EU/VAL) – Impreso + Manuscrito (On‑Prem)

Plantilla de repositorio para construir un sistema OCR completo: detección (DBNet‑like), reconocimiento impreso (CRNN+CTC) y reconocimiento manuscrito (HTR). Incluye métricas (CER/WER), pipeline de datos, exportación a ONNX y servidor FastAPI. 

> **Estados**: código base funcional como esqueleto. Sustituye/añade modelos SOTA y datasets propios. 

## Estructura
```
ocr-system/
  config/
  common/
  detector/
  recognizer_printed/
  recognizer_handwritten/
  serving/
  scripts/
  docker/
  tests/
```

## Requisitos
- Python 3.10+
- (CPU) `pip install -r requirements.txt`
- (GPU) instala PyTorch con CUDA según tu driver y luego `pip install -r requirements-gpu.txt`

## Uso rápido (impreso)
```bash
# 1) Preparar datos (labels en TSV: ruta	texto)
python scripts/split_dataset.py --labels data/labels.tsv --out data/splits

# 2) Entrenar CRNN (impreso)
python recognizer_printed/train_crnn.py   --train data/splits/train.tsv --val data/splits/val.tsv   --alphabet config/alphabet_es_eu_val.txt --epochs 10 --batch 64

# 3) Exportar a ONNX
python recognizer_printed/exporter.py --ckpt outputs/crnn/best.pt --out serving/onnx/crnn.onnx 

# 4) Servir API
uvicorn serving.fastapi_app:app --host 0.0.0.0 --port 8000
```

## Componentes
- **Detección**: plantilla DBNet (pendiente de entrenar con tus anotaciones poligonales).
- **Reconocimiento impreso**: CRNN+CTC con alfabeto ES/EU/VAL.
- **Reconocimiento manuscrito**: HTR (CNN‑BiLSTM‑CTC de arranque) con opción a migrar a TrOCR/Transformer.
- **LM/Léxicos**: hooks para integrar KenLM/lexicones por idioma.

## Licencia
MIT – ver `LICENSE`.

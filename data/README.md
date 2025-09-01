
# Datos

- `labels.tsv` formato: `ruta	transcripcion` (una por línea).
- Usa `scripts/split_dataset.py` para dividir en train/val/test.
- Para detección, anota polígonos por línea/palabra (JSON/COCO/ICDAR); adapta `common/datasets.py`.

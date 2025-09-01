
.PHONY: api
api:
	uvicorn serving.fastapi_app:app --host 0.0.0.0 --port 8000

lint:
	python -m pyflakes . || true

test:
	python -m pytest -q

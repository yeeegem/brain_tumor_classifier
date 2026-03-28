MODEL_PATH=models/brain_tumor_classifier.keras
export MODEL_PATH

MODEL_VERSION=v1_efficientnetv2s_512
export MODEL_VERSION

.PHONY: serve
serve:
	uv run fastapi dev app/serve.py

.PHONY: predict-test
predict-test:
	uv run python predict-test.py

.PHONY: docker-build
docker-build:
	docker build -t brain-tumor-detection:latest .

.PHONY: docker-run
docker-run: docker-build
	docker run -it -p 8080:8080 brain-tumor-detection:latest

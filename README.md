# Brain Tumor Detection

A REST API that classifies brain MRI scans into four categories: **glioma**, **meningioma**, **no tumor**, and **pituitary** tumor.

![Sample MRI scans from the dataset](assets/sample_mri.jpg)

The model is based on **EfficientNetV2S** pretrained on ImageNet, fine-tuned on the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) at 512×512 resolution. It achieves ~96.5% validation accuracy.

## API

`POST /predict` — upload an MRI image, get back the predicted class and confidence scores.

```bash
curl -X POST https://<your-app>.fly.dev/predict \
  -F "file=@brain_scan.jpg"
```

```json
{
  "prediction": "glioma",
  "confidence": 0.97,
  "scores": {
    "glioma": 0.97,
    "meningioma": 0.01,
    "notumor": 0.01,
    "pituitary": 0.01
  },
  "version": "v1_efficientnetv2s_512"
}
```

`GET /health` — liveness check.

## Model

The training notebook is available on [Google Colab](https://colab.research.google.com/drive/1TadwY33H_IvguRIbm8QpJwDIrQ5TtnMz?usp=sharing). A detailed walkthrough of the approach is in the [project presentation](https://docs.google.com/presentation/d/1kO6tsqnGjeZRPzYMjrp2QMltrWzkyhr0EO4SDxotjUo/edit?usp=sharing).

After training, export the model:

```python
model.save("brain_tumor_classifier.keras")
```

Place the file at `models/brain_tumor_classifier.keras` before building the Docker image.

## Running locally

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
make serve
```

## Docker

```bash
make docker-build
make docker-run
```

## Deployment

The app deploys to [Fly.io](https://fly.io) automatically on every push to `main` via GitHub Actions.

**Setup:**

1. Install [flyctl](https://fly.io/docs/hands-on/install-flyctl/) and log in.
2. Create the app:
   ```bash
   flyctl launch --no-deploy
   ```
3. Add your Fly API token to GitHub repository secrets as `FLY_API_TOKEN`.
4. Push to `main`.

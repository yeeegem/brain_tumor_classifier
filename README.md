# Brain Tumor Classifier

A REST API that classifies brain MRI scans into four categories (**glioma**, **meningioma**, **pituitary**, **no tumor**) using a fine-tuned EfficientNetV2S model trained at 512x512 resolution.

![Sample MRI scans from the dataset](assets/sample_mri.jpg)

**96.7% validation accuracy** on the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Kaggle).

The full training notebook is on [Google Colab](https://colab.research.google.com/drive/1TadwY33H_IvguRIbm8QpJwDIrQ5TtnMz?usp=sharing) · [Project presentation](https://docs.google.com/presentation/d/1kO6tsqnGjeZRPzYMjrp2QMltrWzkyhr0EO4SDxotjUo/edit?usp=sharing)

---

## Models Tried

The project ran in two phases: rapid architecture search at 128x128 to find the best backbone, then a high-resolution fine-tuning run at 512x512 on the winner.

| # | Model | Resolution | Strategy | Best Val Acc |
|---|-------|-----------|----------|:---:|
| 1 | Custom CNN (3-layer, from scratch) | 128x128 | Baseline | 91.7% |
| 2 | EfficientNetB0 | 128x128 | Frozen backbone | 91.6% |
| 3 | EfficientNetV2S | 128x128 | Frozen backbone | 89.6% |
| 4 | EfficientNetV2B2 | 128x128 | Frozen backbone | 92.4% |
| 5 | EfficientNetV2B2 + augmentation | 128x128 | Progressive fine-tuning | 96.0% |
| 6 | EfficientNetB0 | 128x128 | Progressive fine-tuning | 94.4% |
| 7 | EfficientNetB3 | 128x128 | Progressive fine-tuning | 93.8% |
| 8 | ResNet50 | 128x128 | Progressive fine-tuning | 95.0% |
| 9 | **EfficientNetV2S** | **512x512** | **Progressive fine-tuning (6 stages)** | **96.7%** ✓ |

### Why EfficientNetV2S at 512x512?

EfficientNetV2S (21.5M params) hit the best accuracy-to-size ratio in the 128px search. Scaling up to 512x512 mattered: brain tumor subtleties like boundaries and texture are resolution-sensitive, and the extra detail pushed accuracy from 89.6% (frozen, 128px) to 96.7% (fine-tuned, 512px).

The full training used a 6-stage **progressive unfreezing** strategy:

| Stage | Layers unfrozen | Learning rate |
|-------|----------------|:---:|
| 1 | Classifier head only | 1e-3 |
| 2 | `top_conv` | 1e-4 |
| 3 | `block6o_*` | 1e-5 |
| 4 | `block6n_*` | 1e-5 |
| 5 | Deeper blocks | 1e-6 |
| 6 | Further refinement | 1e-6 to 1e-9 |

BatchNormalization layers were kept frozen throughout to preserve ImageNet statistics. Each stage used `ReduceLROnPlateau` + `EarlyStopping` + `ModelCheckpoint`.

### Data Augmentation

Early experiments used heavier augmentation (rotation +-5 deg, brightness +-10%, contrast +-10%) but it hurt accuracy at low resolution. The final configuration settled on lighter transforms that preserve diagnostic features:

- Random rotation: +-3 degrees
- Random brightness: +-5%
- Random contrast: +-5%

Horizontal flips were intentionally skipped since brain MRI orientation carries diagnostic meaning.

---

## Results

### Confusion Matrix

![Confusion Matrix, ResNet50 at 128x128](assets/confusion_resnet50.png)

*ResNet50 at 128x128 (95.0% val acc). The pattern holds across models: glioma and meningioma are the hardest pair to separate, while pituitary and no-tumor are classified almost perfectly.*

### GradCAM: What the Model Actually Looks At

[Grad-CAM](https://arxiv.org/abs/1610.02391) highlights the image regions that drove each prediction. Red = high activation, blue = low.

![GradCAM Example](assets/grad-cam.png)

The model consistently focuses on the tumor mass for correct predictions. Misclassified cases (mostly glioma/meningioma confusions) show activations spread across surrounding tissue rather than the tumor core, which is where the decision boundary breaks down.

---

## API

`POST /predict`: upload an MRI image, get back the predicted class and confidence scores.

`GET /health`: liveness check.

---

## Running Locally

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

After training, export the model and place it at `models/brain_tumor_classifier.keras` before building the Docker image:

```python
model.save("brain_tumor_classifier.keras")
```

---

## REST API Example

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

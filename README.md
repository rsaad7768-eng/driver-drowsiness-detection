# Driver Drowsiness Detection

A two-stage computer-vision pipeline that classifies a driver as **ALERT**, **POSSIBLY DROWSY**, or **DROWSY** from a single webcam frame.

Built with TensorFlow/Keras (MobileNetV2 transfer learning) and OpenCV.

---

## How it works

| Stage | Model | Input | Output |
|---|---|---|---|
| 1 | MobileNetV2 + custom head | 64x64 grayscale eye crop | `Closed_Eyes` / `Open_Eyes` |
| 2 | MobileNetV2 + custom head | 64x64 RGB mouth crop | `Yawn` / `No_yawn` |

A face is located with OpenCV's **YuNet** detector, and the 5 facial landmarks it returns are used to crop the eye and mouth regions.

**Decision logic**

```
Closed eyes AND yawn          -> DROWSY
Closed eyes OR  yawn          -> POSSIBLE DROWSINESS
Neither                       -> ALERT
```

## Training approach

1. **Transfer learning** - ImageNet-pretrained MobileNetV2 with the classification head removed and frozen; a `GlobalAveragePooling2D -> Dense(128) -> Dropout -> Dense(1, sigmoid)` head is trained on top.
2. **Augmentation** - random horizontal flip, rotation (0.1), zoom (0.1).
3. **Fine-tuning** - the base model is unfrozen from the last 30 layers and re-trained at a low learning rate (1e-5).
4. **Early stopping** - `monitor="val_loss"`, `patience=3`, best weights restored.

Both models are trained independently and saved as `.keras` files.

## Dataset

[`hoangtung719/drowsiness-dataset`](https://www.kaggle.com/datasets/hoangtung719/drowsiness-dataset) on Kaggle, split into `Train` / `Val` / `Test` folders containing `Closed_Eyes`, `Open_Eyes`, `No_yawn` and `Yawn` classes.

## Results

| Model | Test accuracy |
|---|---|
| Mouth (yawn) classifier | **85.61%** |
| Eye (open/closed) classifier | _add after re-running the notebook_ |

Evaluation uses `classification_report` (precision / recall / F1 per class) and a confusion matrix, both produced in the notebook.

## Running it

1. Open `drowsiness_detection.ipynb` in [Google Colab](https://colab.research.google.com/) (GPU runtime recommended).
2. Add your own `kaggle.json` API token to `/content` - **never commit it**.
3. Run all cells top to bottom. The notebook downloads and unzips the dataset, trains both models, evaluates them, and then runs single-image inference.

## Inference

The last section loads the saved models plus the YuNet ONNX face detector, takes an uploaded image, crops the eye and mouth regions, and prints the eye state, mouth state and the final drowsiness verdict.

## Repository layout

```
drowsiness_detection.ipynb   full pipeline: data -> training -> evaluation -> inference
requirements.txt             Python dependencies
.gitignore                   excludes model weights, the Kaggle token and the dataset archive
```

## Notes and next steps

- Trained on a single frame at a time. Temporal smoothing (e.g. a rolling window over consecutive frames or an eye-aspect-ratio counter) would cut false positives in real use.
- The eye model takes grayscale input converted to 3 channels so it can reuse ImageNet weights; a purpose-trained grayscale backbone would be lighter.
- Model weights are not committed. Re-run the notebook to reproduce them.

---

*Rawan Saad - Business Information Systems, Tanta University*

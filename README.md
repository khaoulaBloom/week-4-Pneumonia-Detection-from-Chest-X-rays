# Pneumonia Detection from Chest X-rays

An end-to-end deep learning project for binary chest X-ray classification:
- `NORMAL`
- `PNEUMONIA`

The project includes:
- A training/evaluation pipeline in `src/`
- A Streamlit web app in `app.py` for image upload and real-time prediction
- A saved model at `models/model.h5`

This is for educational use only, not clinical diagnosis.

## 1. Project Overview

This project uses transfer learning with `MobileNetV2` (TensorFlow/Keras) to classify chest X-ray images.

Main workflow:
1. Load train/validation/test datasets from folder structure.
2. Train a binary classifier with early stopping.
3. Evaluate performance with accuracy, classification report, and confusion matrix.
4. Serve predictions in a Streamlit UI.

## 2. Tech Stack

- Python 3
- TensorFlow / Keras
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- Streamlit
- Pillow

Dependencies are listed in `requirements.txt`.

## 3. Project Structure

```text
.
├── app.py                  # Streamlit app (upload + predict)
├── main.py                 # Training/evaluation entry point
├── requirements.txt
├── models/
│   └── model.h5            # Saved trained model
├── data/
│   ├── train/
│   ├── val/
│   └── test/
├── src/
│   ├── config.py           # Hyperparameters and paths
│   ├── data_loader.py      # tf.data dataset loading
│   ├── model.py            # MobileNetV2-based architecture
│   ├── train.py            # Training loop + early stopping
│   ├── evaluate.py         # Evaluation metrics + confusion matrix
│   └── utils.py            # Utility functions
└── static/
    └── styles.css          # Streamlit custom styling
```

## 4. Dataset Format

The data must follow this directory format:

```text
data/
  train/
    NORMAL/
    PNEUMONIA/
  val/
    NORMAL/
    PNEUMONIA/
  test/
    NORMAL/
    PNEUMONIA/
```

Labels are inferred automatically by `image_dataset_from_directory(...)`.

## 5. Model and Training Details

From `src/model.py` and `src/config.py`:
- Input size: `224 x 224`
- Batch size: `32`
- Backbone: `MobileNetV2(weights="imagenet", include_top=False)`
- Backbone frozen during current training (`base_model.trainable = False`)
- Head: `GlobalAveragePooling2D -> Dropout(0.2) -> Dense(1, sigmoid)`
- Loss: `binary_crossentropy`
- Optimizer: `Adam(learning_rate=1e-4)`
- Metric: `accuracy`
- Early stopping: monitor `val_loss`, `patience=3`, restore best weights
- Epochs: `10`

## 6. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 7. Run Training + Evaluation

```bash
source .venv/bin/activate
python main.py
```

This will:
1. Load datasets
2. Train model
3. Evaluate on test set
4. Plot training curves
5. Save model to `models/model.h5`

## 8. Run the Streamlit App

```bash
source .venv/bin/activate
streamlit run app.py
```

Open the local URL shown in terminal (usually `http://localhost:8501`).

## 9. Inference Behavior

In `app.py`, prediction is done on uploaded image as:
1. Convert to RGB
2. Resize to `224 x 224`
3. Convert to array and run model inference
4. Threshold at `0.5`:
   - `>= 0.5` -> `PNEUMONIA`
   - `< 0.5` -> `NORMAL`

The app displays:
- Predicted class
- Confidence score
- Estimated probabilities for both classes

## 10. Current Limitations

- Dataset is class-imbalanced (more pneumonia samples than normal), which can bias predictions.
- Validation split is very small, which can make model selection unstable.
- Model is trained as binary classifier only; no disease subtype explanation.
- No clinical calibration or explainability included.

## 11. Suggested Improvements

1. Add class weighting or oversampling to reduce imbalance bias.
2. Fine-tune upper layers of `MobileNetV2` after initial training.
3. Expand and rebalance validation data.
4. Add metrics like ROC-AUC, precision-recall, and threshold tuning.
5. Add explainability (Grad-CAM) in app.

## 12. Troubleshooting

- `Model file not found at models/model.h5`
  - Train first with `python main.py`, or place model at `models/model.h5`.

- `ModuleNotFoundError: No module named tensorflow`
  - Activate virtual environment and install dependencies:
    - `source .venv/bin/activate`
    - `pip install -r requirements.txt`

- Streamlit port already in use
  - Run on a different port:
    - `streamlit run app.py --server.port 8511`

## 13. Disclaimer

This project is for learning and experimentation only.  
It must not be used for real medical decision-making.

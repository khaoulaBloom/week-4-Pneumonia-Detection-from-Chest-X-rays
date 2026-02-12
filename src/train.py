from tensorflow import keras
from .config import EPOCHS, LEARNING_RATE, MODEL_PATH
from .model import build_model

def train_model(train_dataset, val_dataset):
   

    model = build_model()

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS
    )

    model.save(MODEL_PATH)

    return model, history


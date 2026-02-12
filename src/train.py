from tensorflow import keras
from tensorflow.keras.callbacks import EarlyStopping
from .config import EPOCHS, LEARNING_RATE, MODEL_PATH
from .model import build_model


def train_model(train_dataset, val_dataset):
    """
    Builds, compiles and trains the model.
    Includes EarlyStopping to prevent overfitting.
    """

    # Build model
    model = build_model()

    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    # EarlyStopping callback
    early_stop = EarlyStopping(
        monitor='val_loss',          # Watch validation loss
        patience=3,                  # Stop if no improvement for 3 epochs
        restore_best_weights=True    # Restore best model weights
    )

    # Train model
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS,
        callbacks=[early_stop],      # <-- Added here
        verbose=1
    )

    # Save trained model
    model.save(MODEL_PATH)

    return model, history

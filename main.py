from src.data_loader import load_datasets
from src.train import train_model
from src.evaluate import evaluate_model
from src.config import TRAIN_DIR, VAL_DIR, TEST_DIR
from src.utils import plot_training, predict_image


def main():
   
    # Load datasets
    train_dataset, val_dataset, test_dataset = load_datasets(
        TRAIN_DIR, VAL_DIR, TEST_DIR
    )

    # Train model
    model, history = train_model(train_dataset, val_dataset)

    # Evaluate model
    evaluate_model(model, test_dataset)

    # Plot training curves
    plot_training(history)

    # Predict a single image (change to a real filename!)
    predict_image(
        model,
        "data/test/NORMAL/NORMAL2-IM-1427-0001.jpeg"
    )


if __name__ == "__main__":
    main()

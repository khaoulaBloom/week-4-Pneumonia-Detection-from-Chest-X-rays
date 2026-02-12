from src.data_loader import load_datasets
from src.train import train_model
from src.evaluate import evaluate_model
from src.config import TRAIN_DIR, VAL_DIR, TEST_DIR
from src.utils import check_images

def main():

    # Load data
    train_dataset, val_dataset, test_dataset = load_datasets(
        TRAIN_DIR, VAL_DIR, TEST_DIR
    )

    # Train model
    model, history = train_model(train_dataset, val_dataset)

    # Evaluate model
    evaluate_model(model, test_dataset)


    check_images("data/train")
    check_images("data/val")
    check_images("data/test")

if __name__ == "__main__":
    main()

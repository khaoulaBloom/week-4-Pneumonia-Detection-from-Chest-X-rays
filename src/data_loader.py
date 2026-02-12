import tensorflow as tf
from tensorflow import keras
try:
    from .config import IMG_SIZE, BATCH_SIZE
except ImportError:
    from config import IMG_SIZE, BATCH_SIZE

def load_datasets(train_dir, val_dir, test_dir):
   

    train_dataset = keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary"
    )

    val_dataset = keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary"
    )

    test_dataset = keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary"
    )

    train_dataset = train_dataset.ignore_errors()
    val_dataset = val_dataset.ignore_errors()
    test_dataset = test_dataset.ignore_errors()

    autotune = tf.data.AUTOTUNE
    train_dataset = train_dataset.prefetch(autotune)
    val_dataset = val_dataset.prefetch(autotune)
    test_dataset = test_dataset.prefetch(autotune)

    return train_dataset, val_dataset, test_dataset

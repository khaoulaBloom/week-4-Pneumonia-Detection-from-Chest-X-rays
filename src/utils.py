import os
from PIL import Image

def check_images(directory):
    for root, dirs, files in os.walk(directory):
        for file in files:
            file_path = os.path.join(root, file)
            try:
                img = Image.open(file_path)
                img.verify()
            except:
                print("Removing corrupted file:", file_path)
                os.remove(file_path)

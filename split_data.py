import os
import shutil
import random

dataset_dir = "./dataset2"
output_dir = "./dataset"

train_dir = os.path.join(output_dir, "train")
val_dir = os.path.join(output_dir, "val")

for dir_path in [train_dir, val_dir]:
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

val_ratio = 0.2

for class_name in os.listdir(dataset_dir):

    class_path = os.path.join(dataset_dir, class_name)
    if not os.path.isdir(class_path):
        continue

    images = os.listdir(class_path)
    random.shuffle(images)

    val_size = int(len(images) * val_ratio)
    val_images = images[:val_size]
    train_images = images[val_size:]

    os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
    os.makedirs(os.path.join(val_dir, class_name), exist_ok=True)

    for img in train_images:
        shutil.copy(os.path.join(class_path, img), os.path.join(train_dir, class_name, img))

    for img in val_images:
        shutil.copy(os.path.join(class_path, img), os.path.join(val_dir, class_name, img))

print("Dataset split complete!")

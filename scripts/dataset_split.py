import os
import random
import shutil

"""
Script para dividir os dados entre treino e teste.
"""

data_dir = 'cats_and_dogs'
base_dir = 'dataset'
train_ratio = 0.8

classes = ['class_cat', 'class_dog']

for name in classes:
    src_dir = os.path.join(data_dir, name)
    imgs = os.listdir(src_dir)
    random.shuffle(imgs)

    train_count = int(len(imgs) * train_ratio)
    train_imgs = imgs[:train_count]
    test_imgs = imgs[train_count:]

    for split, split_imgs in zip(['train', 'test'], [train_imgs, test_imgs]):
        dest_dir = os.path.join(base_dir, split, name)
        os.makedirs(dest_dir, exist_ok=True)

        for img in split_imgs:
            src_path = os.path.join(src_dir, img)
            dest_path = os.path.join(dest_dir, img)
            shutil.copy2(src_path, dest_path)

print("Divisão concluída! :)")


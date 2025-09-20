import os
from tensorflow.keras.datasets import cifar10
from PIL import Image

os.makedirs("data", exist_ok=True)

(x_train, y_train), (x_test, y_test) = cifar10.load_data()

class_names = ['airplane','automobile','bird','cat','deer',
               'dog','frog','horse','ship','truck']

# اختيار 5 صور من كل صنف
for idx, name in enumerate(class_names):
    imgs_idx = (y_test.flatten() == idx).nonzero()[0][:5]  # أول 5 صور
    for i, img_idx in enumerate(imgs_idx):
        img = Image.fromarray(x_test[img_idx])
        img.save(f"data/{name}_{i}.png")

print("✔ تم حفظ صور CIFAR-10 التجريبية في data/")
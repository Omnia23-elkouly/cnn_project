import os, pickle, json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import datasets, layers, models
from tensorflow.keras.utils import to_categorical

# إنشاء المجلدات اللازمة
os.makedirs("model", exist_ok=True)

# 1) تحميل بيانات CIFAR-10
(x_train, y_train), (x_test, y_test) = datasets.cifar10.load_data()

print("Train data shape:", x_train.shape)
print("Test data shape:", x_test.shape)

# 2) المعالجة المسبقة
x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32") / 255.0
y_train = to_categorical(y_train, 10)
y_test  = to_categorical(y_test, 10)

# 3) بناء النموذج
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# 4) التدريب
history = model.fit(
    x_train, y_train,
    epochs=10,
    batch_size=64,
    validation_data=(x_test, y_test)
)

# 5) التقييم
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print("\nTest Accuracy:", test_acc)

# 6) حفظ النموذج والتاريخ وأسماء الفئات
model.save("model/cnn_model.h5")
with open("model/history.pkl", "wb") as f:
    pickle.dump(history.history, f)

class_names = ['airplane','automobile','bird','cat','deer',
               'dog','frog','horse','ship','truck']
with open("model/class_names.json", "w") as f:
    json.dump(class_names, f)

print("✔ Saved: model/cnn_model.h5, model/history.pkl, model/class_names.json")

# 7) حفظ الرسوم البيانية
plt.figure()
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.legend(); plt.title('Accuracy'); plt.xlabel('Epoch'); plt.ylabel('Acc')
plt.savefig("model/accuracy.png", bbox_inches='tight')

plt.figure()
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend(); plt.title('Loss'); plt.xlabel('Epoch'); plt.ylabel('Loss')
plt.savefig("model/loss.png", bbox_inches='tight')

print("✔ Saved: model/accuracy.png & model/loss.png")
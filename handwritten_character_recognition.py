# ------------------------------
# Task 3: Handwritten Character Recognition
# CodeAlpha Internship Project
# ------------------------------

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Dropout
from tensorflow.keras.utils import to_categorical

# ------------------------------
# STEP 1: Load Dataset (MNIST)
# ------------------------------
print("Loading MNIST dataset...")
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Reshape for CNN (28x28x1)
x_train = x_train.reshape((x_train.shape[0], 28, 28, 1))
x_test = x_test.reshape((x_test.shape[0], 28, 28, 1))

# Normalize (0–255 → 0–1)
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# One-hot encode labels
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

print("Dataset ready:", x_train.shape, y_train.shape)

# ------------------------------
# STEP 2: Build CNN Model
# ------------------------------
model = Sequential([
    Conv2D(32, kernel_size=(3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D(pool_size=(2,2)),
    Conv2D(64, kernel_size=(3,3), activation='relu'),
    MaxPooling2D(pool_size=(2,2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# ------------------------------
# STEP 3: Train Model
# ------------------------------
print("Training started...")
history = model.fit(
    x_train, y_train,
    epochs=5, batch_size=128,
    validation_data=(x_test, y_test)
)

# ------------------------------
# STEP 4: Evaluate Model
# ------------------------------
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n✅ Test Accuracy: {acc*100:.2f}%")

# ------------------------------
# STEP 5: Save Model
# ------------------------------
model.save("mnist_cnn_model.h5")
print("Model saved as mnist_cnn_model.h5")

# ------------------------------
# STEP 6: Test Prediction
# ------------------------------
plt.imshow(x_test[0].reshape(28,28), cmap="gray")
plt.title(f"Predicted: {np.argmax(model.predict(x_test[0].reshape(1,28,28,1)))}")
plt.show()

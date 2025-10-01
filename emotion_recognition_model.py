# ------------------------------
# Task 2: Emotion Recognition from Speech
# CodeAlpha Internship Project
# ------------------------------

import os
import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout

# ------------------------------
# STEP 1: Dataset & Emotion Labels
# ------------------------------
DATA_PATH = "ravdess/"   # <- Change this to your dataset folder

emotions = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

# ------------------------------
# STEP 2: Feature Extraction (MFCC)
# ------------------------------
def extract_features(file_path):
    audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast')
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    return np.mean(mfccs.T, axis=0)

# ------------------------------
# STEP 3: Load Data
# ------------------------------
def load_data(data_path=DATA_PATH):
    x, y = [], []
    for root, dirs, files in os.walk(data_path):
        for file in files:
            if file.endswith(".wav"):
                file_path = os.path.join(root, file)
                emotion_label = emotions[file.split("-")[2]]
                features = extract_features(file_path)
                x.append(features)
                y.append(emotion_label)
    return np.array(x), np.array(y)

print("Loading dataset...")
x, y = load_data()
print("Dataset loaded:", x.shape, y.shape)

# ------------------------------
# STEP 4: Encode Labels
# ------------------------------
le = LabelEncoder()
y = to_categorical(le.fit_transform(y))

# Train/Test Split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Expand dimension for LSTM input
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)

# ------------------------------
# STEP 5: Build LSTM Model
# ------------------------------
model = Sequential()
model.add(LSTM(256, return_sequences=False, input_shape=(40,1)))
model.add(Dropout(0.3))
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(y.shape[1], activation='softmax'))

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# ------------------------------
# STEP 6: Train Model
# ------------------------------
print("Training started...")
history = model.fit(
    x_train, y_train, epochs=50, batch_size=32,
    validation_data=(x_test, y_test)
)

# ------------------------------
# STEP 7: Evaluate Model
# ------------------------------
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n✅ Test Accuracy: {acc*100:.2f}%")

# ------------------------------
# STEP 8: Save Model
# ------------------------------
model.save("emotion_recognition_model.h5")
print("Model saved as emotion_recognition_model.h5")

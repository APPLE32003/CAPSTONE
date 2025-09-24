import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Dense, LSTM, TimeDistributed, Reshape, Flatten
from tensorflow.keras.optimizers import Adam
import cv2
import numpy as np

# Define input shape (height, width, channels)
IMG_HEIGHT, IMG_WIDTH, CHANNELS = 32, 128, 1  # Adjust based on your dataset
SEQUENCE_LENGTH = 5  # Number of digits in the meter

# CNN Feature Extractor
input_layer = Input(shape=(IMG_HEIGHT, IMG_WIDTH, CHANNELS))
x = Conv2D(32, (3, 3), activation='relu', padding='same')(input_layer)
x = MaxPooling2D((2, 2))(x)
x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
x = MaxPooling2D((2, 2))(x)
x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
x = MaxPooling2D((2, 2))(x)
x = Flatten()(x)  # Preserve spatial relationships

# Compute valid feature size
feature_size = x.shape[-1] // SEQUENCE_LENGTH if x.shape[-1] % SEQUENCE_LENGTH == 0 else 128
x = Dense(SEQUENCE_LENGTH * feature_size, activation='relu')(x)  # Ensure divisibility
x = Reshape((SEQUENCE_LENGTH, feature_size))(x)

# LSTM Layer
x = LSTM(128, return_sequences=True)(x)
x = LSTM(64, return_sequences=True)(x)

# Fully Connected Layer (TimeDistributed for sequence prediction)
output_layer = TimeDistributed(Dense(10, activation='softmax'))(x)  # 10 classes (digits 0-9)

# Build Model
model = Model(inputs=input_layer, outputs=output_layer)
model.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['accuracy'])

# Summary
model.summary()

# Load and preprocess user image
def preprocess_image(image_path):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    image = cv2.resize(image, (IMG_WIDTH, IMG_HEIGHT))
    image = image.astype('float32') / 255.0
    image = np.expand_dims(image, axis=-1)  # Add channel dimension
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    return image

# Example usage:
# user_image = preprocess_image("path/to/user/image.jpg")
# prediction = model.predict(user_image)
# print("Predicted Sequence:", np.argmax(prediction, axis=-1))

# Example usage:
user_image = preprocess_image("wm2.jpg")
prediction = model.predict(user_image)
print("Predicted Sequence:", np.argmax(prediction, axis=-1))

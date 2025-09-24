import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.datasets import mnist

MODEL_FILENAME = "digit_recognizer_whole.h5"
INPUT_SIZE = 64  # Increased from 28 to 64

##############################
# 1. Build and Train the CNN #
##############################

def build_model():
    model = Sequential()
    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(INPUT_SIZE, INPUT_SIZE, 1)))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(10, activation='softmax'))  # Output layer for digit classification
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

def train_model():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    
    # Resize MNIST dataset to match new input size (64x64)
    x_train_resized = np.array([cv2.resize(img, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_CUBIC) for img in x_train])
    x_test_resized = np.array([cv2.resize(img, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_CUBIC) for img in x_test])
    
    x_train = x_train_resized.astype('float32') / 255.0
    x_test = x_test_resized.astype('float32') / 255.0
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)
    
    model = build_model()
    model.fit(x_train, y_train, batch_size=128, epochs=5, validation_data=(x_test, y_test))
    
    loss, acc = model.evaluate(x_test, y_test)
    print("Test accuracy: {:.2f}%".format(acc * 100))
    
    return model

def load_or_train_model():
    if os.path.exists(MODEL_FILENAME):
        print("Loading model from file...")
        model = tf.keras.models.load_model(MODEL_FILENAME)
    else:
        print("Training new model...")
        model = train_model()
        model.save(MODEL_FILENAME)
        print(f"Model saved to {MODEL_FILENAME}")
    return model

#########################################
# 2. Preprocessing and Image Prediction #
#########################################

def preprocess_image(image_path):
    """
    Reads the water meter image, converts it to grayscale, resizes to 64x64, 
    normalizes pixel values, and reshapes it for the CNN.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at path: {image_path}")
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Resize using INTER_CUBIC for better quality
    resized = cv2.resize(gray, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_CUBIC)
    
    # Show enlarged input image
    enlarged_display = cv2.resize(resized, (INPUT_SIZE * 4, INPUT_SIZE * 4), interpolation=cv2.INTER_CUBIC)
    cv2.imshow("Final Input Image", enlarged_display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Normalize and reshape
    processed_image = resized.astype('float32') / 255.0
    processed_image = np.expand_dims(processed_image, axis=-1)
    processed_image = np.expand_dims(processed_image, axis=0)
    
    return processed_image

def predict_image(model, processed_image):
    """
    Uses the trained CNN model to predict the water meter reading on the full image.
    """
    prediction = model.predict(processed_image)
    predicted_digit = np.argmax(prediction, axis=1)[0]
    print(f"Predicted Reading: {predicted_digit}")
    
    return predicted_digit

#########################
# 3. Main Implementation#
#########################

if __name__ == "__main__":
    model = load_or_train_model()
    
    image_path = "wm2.jpg"  # Replace with your actual image file
    processed_image = preprocess_image(image_path)
    
    final_reading = predict_image(model, processed_image)
    print("Final Water Meter Reading:", final_reading)

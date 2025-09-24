import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (Conv2D, BatchNormalization, Activation, 
                                     MaxPooling2D, Flatten, Dense, Dropout, 
                                     GlobalAveragePooling2D, Input, Add)
from tensorflow.keras.models import Model
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.datasets import mnist

MODEL_FILENAME = "resnet_digit_recognizer.h5"

##############################
# 1. ResNet-18 Architecture #
##############################

def resnet_block(x, filters, kernel_size=3, stride=1):
    """
    Creates a single residual block with two convolutional layers and a skip connection.
    """
    shortcut = x  # Save the original input for the residual connection

    # First convolutional layer
    x = Conv2D(filters, kernel_size=kernel_size, strides=stride, padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    # Second convolutional layer
    x = Conv2D(filters, kernel_size=kernel_size, strides=1, padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)

    # Skip connection
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = Conv2D(filters, kernel_size=1, strides=stride, padding='same', use_bias=False)(shortcut)
        shortcut = BatchNormalization()(shortcut)

    x = Add()([x, shortcut])
    x = Activation('relu')(x)

    return x

def build_resnet18():
    """
    Builds a simplified ResNet-18 model for digit recognition.
    """
    inputs = Input(shape=(28, 28, 1))

    # Initial convolutional layer
    x = Conv2D(64, kernel_size=3, strides=1, padding='same', use_bias=False)(inputs)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    # Residual blocks
    x = resnet_block(x, 64)
    x = resnet_block(x, 64)

    x = resnet_block(x, 128, stride=2)
    x = resnet_block(x, 128)

    x = resnet_block(x, 256, stride=2)
    x = resnet_block(x, 256)

    x = resnet_block(x, 512, stride=2)
    x = resnet_block(x, 512)

    # Global Average Pooling & Fully Connected Layer
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    outputs = Dense(10, activation='softmax')(x)

    model = Model(inputs, outputs)
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

def train_model():
    """
    Trains the ResNet-18 model on the MNIST dataset.
    """
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    model = build_resnet18()
    model.fit(x_train, y_train, batch_size=128, epochs=10, validation_data=(x_test, y_test))
    loss, acc = model.evaluate(x_test, y_test)
    print("Test accuracy: {:.2f}%".format(acc * 100))
    return model

def load_or_train_model():
    """
    Loads an existing model or trains a new one if not found.
    """
    if os.path.exists(MODEL_FILENAME):
        print("Loading model from file...")
        model = tf.keras.models.load_model(MODEL_FILENAME)
    else:
        print("Training new model...")
        model = train_model()
        model.save(MODEL_FILENAME)
        print(f"Model saved to {MODEL_FILENAME}")
    return model

########################################
# 2. Segmenting the Water Meter Image  #
########################################

def segment_digits(image_path):
    """
    Read the water meter image, apply adaptive thresholding,
    and extract contours representing individual digits.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at path: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Adaptive thresholding for different background conditions
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    # Find contours
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    digit_regions = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / float(h)

        # Filter by aspect ratio and size (adjust for better results)
        if 0.4 <= aspect_ratio <= 1.2 and w > 10 and h > 20:
            digit_regions.append((x, y, w, h))
    
    # Sort regions from left to right
    digit_regions.sort(key=lambda b: b[0])

    digit_images = []
    for (x, y, w, h) in digit_regions:
        digit_img = thresh[y:y+h, x:x+w]
        digit_img = cv2.resize(digit_img, (28, 28))
        digit_images.append(digit_img)
    
    return digit_images

#########################################
# 3. Preprocessing and Digit Prediction #
#########################################

def preprocess_digit_for_model(digit):
    """
    Normalize and reshape a single digit image for CNN input.
    """
    digit = digit.astype('float32') / 255.0
    digit = np.expand_dims(digit, axis=-1)  # Shape becomes (28, 28, 1)
    digit = np.expand_dims(digit, axis=0)    # Shape becomes (1, 28, 28, 1)
    return digit

def predict_digits(model, digit_images):
    """
    Uses the trained ResNet-18 model to predict each segmented digit.
    """
    reading = ""
    for i, digit in enumerate(digit_images):
        cv2.imshow(f"Segmented Digit {i}", digit)
        processed = preprocess_digit_for_model(digit)
        prediction = model.predict(processed)
        predicted_digit = np.argmax(prediction, axis=1)[0]
        print(f"Segment {i} predicted as: {predicted_digit}")
        reading += str(predicted_digit)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return reading

#########################
# 4. Main Implementation#
#########################

if __name__ == "__main__":
    # Load or train the ResNet-18 model
    model = load_or_train_model()
    
    # Path to your water meter image
    image_path = "wm4.png"  # Replace with your image file
    digit_images = segment_digits(image_path)
    
    # Predict each segmented digit using the trained CNN
    final_reading = predict_digits(model, digit_images)
    print("Final Water Meter Reading:", final_reading)

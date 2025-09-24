import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.datasets import mnist

MODEL_FILENAME = "digit_recognizer.h5"

##############################
# 1. Build and Train the CNN #
##############################

def build_model():
    model = Sequential()
    # Convolutional block 1
    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    # Convolutional block 2
    model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    # Fully connected layers
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(10, activation='softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

def train_model():
    # Load MNIST dataset
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    # Preprocess images: normalize and add channel dimension
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)
    # One-hot encode labels
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)
    model = build_model()
    model.fit(x_train, y_train, batch_size=128, epochs=5, validation_data=(x_test, y_test))
    loss, acc = model.evaluate(x_test, y_test)
    print("Test accuracy: {:.2f}%".format(acc * 100))
    return model

def load_or_train_model():
    # Check if the model is already saved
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
    Reads a water meter image, converts it to grayscale, applies Otsu's thresholding,
    and extracts individual digits using Connected Components Analysis.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at path: {image_path}")

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply thresholding to binarize the image
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Apply connected components analysis
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh, connectivity=8)

    # Define size constraints for valid digits
    min_area = 100   # Minimum area to remove small noise
    max_area = 5000  # Maximum area to prevent multiple digits in one component

    # Extract digit regions
    digit_regions = []
    for i in range(1, num_labels):  # Skip background (label 0)
        x, y, w, h, area = stats[i]

        # Filter based on area constraints
        if min_area <= area <= max_area:
            digit_regions.append((x, y, w, h))

    # Sort regions from left to right
    digit_regions.sort(key=lambda b: b[0])

    # Extract and resize digits
    digit_images = []
    for (x, y, w, h) in digit_regions:
        digit_img = thresh[y:y+h, x:x+w]
        digit_img = cv2.resize(digit_img, (28, 28))  # Resize to 28x28 pixels
        digit_images.append(digit_img)
        cv2.imwrite(f"digit_{len(digit_images)-1}.jpg", digit_img)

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
    Uses the trained CNN model to predict each segmented digit.
    Prints out the segment index and its predicted value.
    Returns the final combined reading.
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
    # Load or train the CNN model (only trains if no saved model exists)
    model = load_or_train_model()
    
    # Path to your water meter image
    image_path = "1.png"  # Replace with your image file
    digit_images = segment_digits(image_path)
    
    # Predict each segmented digit using the trained CNN
    final_reading = predict_digits(model, digit_images)
    print("Final Water Meter Reading:", final_reading)

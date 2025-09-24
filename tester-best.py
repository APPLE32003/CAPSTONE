import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.datasets import mnist

MODEL_FILENAME = "digit_recognizer_improved.h5"

def build_model():
    model = Sequential()
    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))  # Extra layer for better feature extraction
    model.add(Flatten())
    model.add(Dense(256, activation='relu'))  # Increased neuron count
    model.add(Dropout(0.5))
    model.add(Dense(10, activation='softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

def train_model():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)
    
    datagen = ImageDataGenerator(
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1
    )
    model = build_model()
    model.fit(datagen.flow(x_train, y_train, batch_size=128),
              epochs=10, validation_data=(x_test, y_test))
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

def segment_digits(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at path: {image_path}")
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply Otsu's thresholding (invert image for white digits on black background)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Apply morphological operations to remove small noise
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Ensure exactly 6 equal-width compartments
    num_compartments = 6
    img_width = gray.shape[1]
    compartment_width = img_width // num_compartments


    digit_images = []
    
    for i in range(num_compartments):
        new_x = i * compartment_width
        compartment = thresh[:, new_x:new_x + compartment_width]
        compartment = cv2.medianBlur(compartment, 3)
        
        contours, _ = cv2.findContours(compartment, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            digit_img = compartment[y:y+h, x:x+w]
            digit_img = cv2.resize(digit_img, (28, 28))
            digit_images.append(digit_img)
    
    return digit_images

def preprocess_digit_for_model(digit):
    # Define a border width (in pixels) to sample from the edges.
    border_width = 2
    
    # Extract border pixels from top, bottom, left, and right edges.
    top_border = digit[:border_width, :]
    bottom_border = digit[-border_width:, :]
    left_border = digit[:, :border_width]
    right_border = digit[:, -border_width:]
    
    # Concatenate all border pixels into a single array.
    border_pixels = np.concatenate([top_border.flatten(), bottom_border.flatten(),
                                    left_border.flatten(), right_border.flatten()])
    
    # Compute the average intensity of the border pixels.
    border_mean = np.mean(border_pixels)
    
    # If the border mean is very high (indicating a white background), invert the image.
    if border_mean > 200:  # Adjust threshold if needed
        digit = cv2.bitwise_not(digit)
    
    # Normalize the image for model input.
    digit = digit.astype('float32') / 255.0
    digit = np.expand_dims(digit, axis=-1)
    digit = np.expand_dims(digit, axis=0)
    return digit



def predict_digits(model, digit_images):
    reading = ""
    for i, digit in enumerate(digit_images):
        cv2.imshow(f"Segmented Digit {i}", digit)
        processed = preprocess_digit_for_model(digit)
        # Squeeze the processed image from shape (1, 28, 28, 1) to (28, 28)
        display_img = np.squeeze(processed, axis=(0, -1))
        # Convert the float image back to 8-bit for display (scale from [0,1] to [0,255]) 
        # display_img = (display_img * 255).astype('uint8')
        # cv2.imshow(f"Segmented Digit {i}", display_img)
        prediction = model.predict(processed)
        predicted_digit = np.argmax(prediction, axis=1)[0]
        print(f"Segment {i} predicted as: {predicted_digit}")
        reading += str(predicted_digit)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return reading

if __name__ == "__main__":
    model = load_or_train_model()
    image_path = "wm2.jpg"
    digit_images = segment_digits(image_path)
    final_reading = predict_digits(model, digit_images)
    print("Final Water Meter Reading:", final_reading)

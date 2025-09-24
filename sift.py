import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.datasets import mnist

MODEL_FILENAME = "digit_recognizer_sift.h5"

def compute_sift_heatmap(image):
    """
    Given a grayscale image (uint8), compute a SIFT keypoint heatmap.
    The heatmap is a binary image (28x28) with white dots where keypoints are detected.
    """
    sift = cv2.SIFT_create()
    keypoints = sift.detect(image, None)
    heatmap = np.zeros(image.shape, dtype=np.uint8)
    for kp in keypoints:
        x, y = int(round(kp.pt[0])), int(round(kp.pt[1]))
        cv2.circle(heatmap, (x, y), 1, 255, -1)  # Draw small white circle
    return heatmap

def stack_with_sift(image):
    """
    Given a grayscale image (28x28 uint8), compute its SIFT heatmap
    and stack both channels to form a (28,28,2) image.
    """
    heatmap = compute_sift_heatmap(image)
    # Normalize both channels to [0, 1]
    img_norm = image.astype('float32') / 255.0
    heat_norm = heatmap.astype('float32') / 255.0
    stacked = np.stack([img_norm, heat_norm], axis=-1)
    return stacked

def build_model():
    # Update input_shape to (28, 28, 2) to accept both the gray image and SIFT heatmap.
    model = Sequential()
    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 2)))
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
    # x_train and x_test are originally (n, 28, 28) in uint8.
    # Create two-channel inputs using the original gray images and their SIFT heatmaps.
    x_train_multi = np.array([stack_with_sift(img) for img in x_train])
    x_test_multi = np.array([stack_with_sift(img) for img in x_test])
    
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)
    
    datagen = ImageDataGenerator(
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1
    )
    model = build_model()
    model.fit(datagen.flow(x_train_multi, y_train, batch_size=128),
              epochs=10, validation_data=(x_test_multi, y_test))
    loss, acc = model.evaluate(x_test_multi, y_test)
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
    """
    Segments digits from the input image using thresholding for contour detection,
    then extracts the corresponding regions from the original gray image.
    The output digits are still in grayscale (28x28 uint8).
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at path: {image_path}")
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Use thresholding solely for segmentation purposes.
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Ensure exactly 5 equal-width compartments (adjust as needed)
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
            # Extract digit region from the original gray image
            digit_img = gray[y:y+h, new_x + x:new_x + x + w]
            digit_img = cv2.resize(digit_img, (28, 28))
            digit_images.append(digit_img)
    
    return digit_images

def preprocess_digit_for_model(digit):
    """
    Given a segmented grayscale digit image (28x28 uint8),
    compute its SIFT heatmap and stack it as a second channel.
    """
    heatmap = compute_sift_heatmap(digit)
    digit_norm = digit.astype('float32') / 255.0
    heat_norm = heatmap.astype('float32') / 255.0
    stacked = np.stack([digit_norm, heat_norm], axis=-1)
    stacked = np.expand_dims(stacked, axis=0)  # Shape becomes (1, 28, 28, 2)
    return stacked

def apply_sift_to_digit(digit):
    """
    For visualization only: Draw SIFT keypoints on the digit image.
    """
    sift = cv2.SIFT_create()
    if digit.dtype != np.uint8:
        digit_uint8 = (digit * 255).astype(np.uint8)
    else:
        digit_uint8 = digit
    keypoints, _ = sift.detectAndCompute(digit_uint8, None)
    digit_sift = cv2.drawKeypoints(digit_uint8, keypoints, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    return digit_sift

def predict_digits(model, digit_images):
    reading = ""
    for i, digit in enumerate(digit_images):
        # For visualization, show the SIFT keypoints on the segmented gray image.
        digit_sift = apply_sift_to_digit(digit)
        cv2.imshow(f"SIFT Features for Digit {i}", digit_sift)
        
        processed = preprocess_digit_for_model(digit)
        prediction = model.predict(processed)
        predicted_digit = np.argmax(prediction, axis=1)[0]
        print(f"Segment {i} predicted as: {predicted_digit}")
        reading += str(predicted_digit)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return reading

if __name__ == "__main__":
    model = load_or_train_model()
    # Use your water meter image path here.
    # image_path = "./dataset/easy_samples/10.png"
    image_path = "wm3.png"
    digit_images = segment_digits(image_path)
    final_reading = predict_digits(model, digit_images)
    print("Final Water Meter Reading:", final_reading)

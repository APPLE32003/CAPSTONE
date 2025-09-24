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
    num_compartments = 5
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
            # # Apply bitplane segmentation on the digit image: only keep bitplane 6
            # digit_img = ((digit_img >> 7) & 1) * 255
            # digit_images.append(digit_img)
            
            # Apply bitplane segmentation: extract bitplane 7 and bitplane 6 and merge them
            bp7 = ((digit_img >> 7) & 1)
            bp6 = ((digit_img >> 6) & 1)
            merged = np.bitwise_or(bp7, bp6) * 255
            digit_images.append(merged)
    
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
        prediction = model.predict(processed)
        predicted_digit = np.argmax(prediction, axis=1)[0]
        print(f"Segment {i} predicted as: {predicted_digit}")
        reading += str(predicted_digit)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return reading

if __name__ == "__main__":
    model = load_or_train_model()
    # image_path = "wm3.png"
    image_path = "./dataset/easy_samples/101.png"
    digit_images = segment_digits(image_path)
    final_reading = predict_digits(model, digit_images)
    print("Final Water Meter Reading:", final_reading)




# import cv2
# import numpy as np
# import matplotlib.pyplot as plt

# # Load an image in grayscale (update the file path as needed)
# img = cv2.imread('./dataset/easy_samples/103.png', cv2.IMREAD_GRAYSCALE)
# # img = cv2.imread('wm3.png', cv2.IMREAD_GRAYSCALE)
# if img is None:
#     raise ValueError("Image not found. Please check the file path.")

# # Function to extract a bitplane from the image as a binary image (0 or 1)
# def extract_bitplane(image, bit):
#     # Right shift and extract the bit by bitwise AND with 1
#     return np.right_shift(image, bit) & 1

# # Extract bitplane 7 and bitplane 6 as binary images (values 0 or 1)
# bitplane7 = extract_bitplane(img, 7)
# bitplane6 = extract_bitplane(img, 6)

# # Merge the two bitplanes using a bitwise OR operation.
# # This sets a pixel to 1 if either bitplane has a 1 in that position.
# merged_bitplane = np.bitwise_or(bitplane7, bitplane6)

# # Multiply by 255 for visualization (convert from 0/1 to 0/255)
# bitplane7_vis = bitplane7 * 255
# bitplane6_vis = bitplane6 * 255
# merged_vis = merged_bitplane * 255

# # Visualization:
# plt.figure(figsize=(12, 4))

# plt.subplot(1, 4, 1)
# plt.imshow(img, cmap='gray')
# plt.title("Original Image")
# plt.axis('off')

# plt.subplot(1, 4, 2)
# plt.imshow(bitplane7_vis, cmap='gray')
# plt.title("Bitplane 7")
# plt.axis('off')

# plt.subplot(1, 4, 3)
# plt.imshow(bitplane6_vis, cmap='gray')
# plt.title("Bitplane 6")
# plt.axis('off')

# plt.subplot(1, 4, 4)
# plt.imshow(merged_vis, cmap='gray')
# plt.title("Merged Bitplane 7 & 6")
# plt.axis('off')

# plt.tight_layout()
# plt.show()


# # import cv2
# # import numpy as np
# # import matplotlib.pyplot as plt

# # # Load an image in grayscale (update the file path as needed)
# # img = cv2.imread('./dataset/easy_samples/10.png', cv2.IMREAD_GRAYSCALE)
# # # img = cv2.imread('wm3.png', cv2.IMREAD_GRAYSCALE)
# # if img is None:
# #     raise ValueError("Image not found. Please check the file path.")

# # # Function to extract a bitplane from the image as a binary image (0 or 1)
# # def extract_bitplane(image, bit):
# #     # Right shift and extract the bit by bitwise AND with 1
# #     return np.right_shift(image, bit) & 1

# # # Extract bitplane 7, bitplane 6, and bitplane 5 as binary images
# # bitplane7 = extract_bitplane(img, 7)
# # bitplane6 = extract_bitplane(img, 6)
# # bitplane5 = extract_bitplane(img, 5)

# # # Merge the three bitplanes using a bitwise OR operation.
# # # A pixel is set to 1 if it is 1 in any of the bitplanes.
# # merged_bitplane = np.bitwise_or(np.bitwise_or(bitplane7, bitplane6), bitplane5)

# # # Multiply by 255 for visualization (convert from 0/1 to 0/255)
# # bitplane7_vis = bitplane7 * 255
# # bitplane6_vis = bitplane6 * 255
# # bitplane5_vis = bitplane5 * 255
# # merged_vis = merged_bitplane * 255

# # # Visualization:
# # plt.figure(figsize=(16, 4))

# # plt.subplot(1, 5, 1)
# # plt.imshow(img, cmap='gray')
# # plt.title("Original Image")
# # plt.axis('off')

# # plt.subplot(1, 5, 2)
# # plt.imshow(bitplane7_vis, cmap='gray')
# # plt.title("Bitplane 7")
# # plt.axis('off')

# plt.subplot(1, 5, 3)
# plt.imshow(bitplane6_vis, cmap='gray')
# plt.title("Bitplane 6")
# plt.axis('off')

# plt.subplot(1, 5, 4)
# plt.imshow(bitplane5_vis, cmap='gray')
# plt.title("Bitplane 5")
# plt.axis('off')

# plt.subplot(1, 5, 5)
# plt.imshow(merged_vis, cmap='gray')
# plt.title("Merged 7,6,5")
# plt.axis('off')

# plt.tight_layout()
# plt.show()

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.datasets import mnist
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

MODEL_FILENAME = "digit_recognizer_custom.h5"

USE_CUSTOM_DATASET = False      # ✅ Train on your dataset (set False to use MNIST)
USE_AUGMENTATION = True         # ✅ Toggle augmentation ON/OFF here
CUSTOM_DATASET_PATH = "dataset" # Your dataset folder with 0–9 subfolders

##############################
# 1. Build and Train the CNN #
##############################
def build_model():
    model = Sequential()

    # Block 1
    model.add(Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(28, 28, 1)))
    model.add(BatchNormalization())
    model.add(Conv2D(32, (3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # Block 2
    model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # Block 3
    model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.4))

    # Fully connected layers
    model.add(Flatten())
    model.add(Dense(256, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(10, activation='softmax'))

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model


def load_custom_dataset():
    img_height, img_width = 28, 28
    batch_size = 32

    # Load training dataset
    train_ds = tf.keras.utils.image_dataset_from_directory(
        CUSTOM_DATASET_PATH,
        labels="inferred",
        label_mode="categorical",   # one-hot encoding
        color_mode="grayscale",
        image_size=(img_height, img_width),
        batch_size=batch_size,
        shuffle=True,
        seed=123,
        validation_split=0.2,
        subset="training"
    )

    # Load validation dataset
    val_ds = tf.keras.utils.image_dataset_from_directory(
        CUSTOM_DATASET_PATH,
        labels="inferred",
        label_mode="categorical",
        color_mode="grayscale",
        image_size=(img_height, img_width),
        batch_size=batch_size,
        shuffle=True,
        seed=123,
        validation_split=0.2,
        subset="validation"
    )

    # Normalization
    normalization_layer = tf.keras.layers.Rescaling(1./255)

    if USE_AUGMENTATION:
        print("✨ Data Augmentation ENABLED")
        data_augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomTranslation(0.1, 0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ])
        # Apply augmentation only to training data
        train_ds = train_ds.map(lambda x, y: (normalization_layer(data_augmentation(x, training=True)), y))
    else:
        print("🚫 Data Augmentation DISABLED")
        train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))

    # Validation set never gets augmented
    val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

    return train_ds, val_ds


def train_model():
    if USE_CUSTOM_DATASET and os.path.exists(CUSTOM_DATASET_PATH):
        print("📂 Training on custom dataset...")
        train_ds, val_ds = load_custom_dataset()
        model = build_model()

        callbacks = [
            EarlyStopping(patience=5, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=3)
        ]

        model.fit(train_ds, validation_data=val_ds, epochs=30, callbacks=callbacks)

    else:
        print("📦 Training on MNIST dataset...")
        (x_train, y_train), (x_test, y_test) = mnist.load_data()

        # Normalize
        x_train = x_train.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0

        x_train = np.expand_dims(x_train, axis=-1)
        x_test = np.expand_dims(x_test, axis=-1)

        # One-hot encode labels
        y_train = to_categorical(y_train, 10)
        y_test = to_categorical(y_test, 10)

        # Convert to tf.data.Dataset
        train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(32).shuffle(1000)
        val_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(32)

        # Normalization layer
        normalization_layer = tf.keras.layers.Rescaling(1./255)

        if USE_AUGMENTATION:
            print("✨ Data Augmentation ENABLED (MNIST)")
            data_augmentation = tf.keras.Sequential([
                tf.keras.layers.RandomRotation(0.1),
                tf.keras.layers.RandomTranslation(0.1, 0.1),
                tf.keras.layers.RandomZoom(0.1),
                tf.keras.layers.RandomContrast(0.1),
            ])
            # Apply augmentation only to training set
            train_ds = train_ds.map(lambda x, y: (normalization_layer(data_augmentation(x, training=True)), y))
        else:
            print("🚫 Data Augmentation DISABLED (MNIST)")
            train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))

        # Validation set never gets augmented
        val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

        model = build_model()

        callbacks = [
            EarlyStopping(patience=5, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=3)
        ]

        model.fit(train_ds, validation_data=val_ds, epochs=30, callbacks=callbacks)

        loss, acc = model.evaluate(val_ds)
        print("Test accuracy: {:.2f}%".format(acc * 100))

    return model


def load_or_train_model():
    if os.path.exists(MODEL_FILENAME):
        print("✅ Loading model from file...")
        model = tf.keras.models.load_model(MODEL_FILENAME)
    else:
        print("⚡ Training new model...")
        model = train_model()
        model.save(MODEL_FILENAME)
        print(f"💾 Model saved to {MODEL_FILENAME}")
    return model


#######################################
# 2. Digit Segmentation + Preprocessing
#######################################
def segment_digits(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at path: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    normalized = cv2.equalizeHist(gray)

    thresh = cv2.adaptiveThreshold(
        normalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )

    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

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

            pad = 6
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(compartment.shape[1], x + w + pad)
            y2 = min(compartment.shape[0], y + h + pad)

            digit_img = compartment[y1:y2, x1:x2]

            digit_img = cv2.resize(digit_img, (20, 20))
            digit_img = np.pad(digit_img, ((4, 4), (4, 4)), mode='constant', constant_values=0)
            digit_img = cv2.resize(digit_img, (28, 28))

            digit_images.append(digit_img)

    return digit_images


#########################################
# 3. Preprocessing and Digit Prediction #
#########################################
def preprocess_digit_for_model(digit):
    digit = digit.astype('float32') / 255.0
    digit = np.expand_dims(digit, axis=-1)
    digit = np.expand_dims(digit, axis=0)
    return digit


def predict_digits(model, digit_images):
    reading = ""
    confidences = []

    for digit in digit_images:
        processed = preprocess_digit_for_model(digit)
        prediction = model.predict(processed, verbose=0)

        predicted_digit = np.argmax(prediction, axis=1)[0]
        confidence = np.max(prediction) * 100
        confidences.append(confidence)

        reading += str(predicted_digit)

    overall_conf = np.mean(confidences) if confidences else 0
    return reading, overall_conf


#########################
# 4. Main Implementation
#########################
if __name__ == "__main__":
    model = load_or_train_model()

    IMAGE_FOLDER = "difficult_samples"   # change this to your folder
    image_files = [f for f in os.listdir(IMAGE_FOLDER) if f.lower().endswith((".png", ".jpg", ".jpeg"))]

    results = []
    total_conf = 0
    count = 0

    for img_file in image_files:
        image_path = os.path.join(IMAGE_FOLDER, img_file)
        print(f"\n🔍 Processing: {image_path}")

        try:
            digit_images = segment_digits(image_path)
            final_reading, overall_conf = predict_digits(model, digit_images)

            results.append((img_file, final_reading, overall_conf))
            total_conf += overall_conf
            count += 1

            print(f"✅ {img_file} → Reading: {final_reading} (Confidence: {overall_conf:.2f}%)")
        except Exception as e:
            print(f"❌ Failed to process {img_file}: {e}")

    print("\n📊 Final Results:")
    for fname, reading, conf in results:
        print(f"{fname} → {reading}  |  Confidence: {conf:.2f}%")

    if count > 0:
        avg_conf = total_conf / count
        print(f"\n🔎 Overall Average Confidence (across {count} images): {avg_conf:.2f}%")

import cv2
import numpy as np

# Load the image
image_path = "wm3.png"
image = cv2.imread(image_path)

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply thresholding to binarize the image
_, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# Apply connected components analysis
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh, connectivity=8)

# Define size constraints for valid digits
min_area = 100   # Minimum area to remove small noise
max_area = 5000  # Maximum area to prevent multiple digits in one component

digit_images = []
for i in range(1, num_labels):  # Skip background (label 0)
    x, y, w, h, area = stats[i]

    # Filter based on area constraints
    if min_area <= area <= max_area:
        digit = gray[y:y+h, x:x+w]
        digit_images.append(digit)
        cv2.imwrite(f"digit_{i}.jpg", digit)

# Show segmented digits
for i, digit in enumerate(digit_images):
    cv2.imshow(f"Digit {i}", digit)

cv2.waitKey(0)
cv2.destroyAllWindows()

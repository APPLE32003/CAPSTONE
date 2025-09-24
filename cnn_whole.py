import cv2
import numpy as np

# Load the image
image_path = "wm4.jpg"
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

# Ensure exactly 6 equal-width compartments
num_compartments = 6
img_width = gray.shape[1]
compartment_width = img_width // num_compartments
img_height = gray.shape[0]

# Process each compartment separately
for i in range(num_compartments):
    new_x = i * compartment_width
    compartment = thresh[:, new_x:new_x + compartment_width]
    
    # Find contours in the compartment
    contours, _ = cv2.findContours(compartment, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Find the largest contour by area
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Adjust x to match original image coordinates
        x += new_x
        
        # Draw bounding box around the largest contour in this compartment
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Green box

# Show image with bounding boxes
cv2.imshow("Detected Digits", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
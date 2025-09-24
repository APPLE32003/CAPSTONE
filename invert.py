import cv2
import numpy as np

# Load the image in grayscale
image_path = "sample1.png"
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

# Invert the colors (white to black and black to white)
inverted_image = cv2.bitwise_not(image)



# Save the result
output_path = "sample1-inverted.png"
cv2.imwrite(output_path, inverted_image)

# Display the result (optional)
cv2.imshow("Inverted Image", inverted_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

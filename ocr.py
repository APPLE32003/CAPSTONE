import cv2
import numpy as np
import pytesseract

# If using Windows, set the path to your Tesseract executable:
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def segment_digits(image_path):
    """
    Reads an image from disk, preprocesses it, finds digit contours,
    and returns a list of digit images.
    """
    # 1. Read and show original image
    image = cv2.imread(image_path)
    # cv2.imshow("Original Image", image)

    # 2. Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # cv2.imshow("Grayscale Image", gray)

    # 3. Upscale for better OCR accuracy
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    # cv2.imshow("Upscaled Image", gray)

    # 4. Histogram Equalization to enhance contrast
    equalized = cv2.equalizeHist(gray)
    # cv2.imshow("Equalized Image", equalized)

    # 5. Gaussian Blur to reduce noise
    blurred = cv2.GaussianBlur(equalized, (5, 5), 0)
    # cv2.imshow("Blurred Image", blurred)

    # 6. Otsu’s Thresholding to get a binary image
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # cv2.imshow("Thresholded Image", thresh)

    # 7. Morphological Close to fill small holes in digits
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
    # cv2.imshow("Closed Image", closed)

    # 8. Find contours
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    digit_regions = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        # Filter by size to remove noise
        if w > 10 and h > 40:  # Adjust as needed
            digit_regions.append((x, y, w, h))

    # Sort digit regions from left to right
    digit_regions.sort(key=lambda b: b[0])

    # 9. Extract each digit as a separate image
    digit_images = []
    for i, (x, y, w, h) in enumerate(digit_regions):
        digit = closed[y:y+h, x:x+w]
        digit = cv2.resize(digit, (50, 100))  # Standardize digit size
        cv2.imshow(f"Segmented Digit {i}", digit)
        digit_images.append(digit)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return digit_images

def clean_digit(digit):
    """
    Further cleans a single digit image for better OCR:
    - Re-threshold using Otsu
    - Morphological operations to remove small noise
    """
    # 1. Convert to binary using Otsu’s threshold
    _, binary = cv2.threshold(digit, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 2. Morphological operations
    kernel = np.ones((2, 2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)  # Fill small holes
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)   # Remove small specks

    # 3. Filter contours by area to keep only the main digit
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cleaned = np.zeros_like(binary)

    min_area = 50  # Adjust if digits are large or small
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > min_area:
            cv2.drawContours(cleaned, [cnt], -1, (255), thickness=cv2.FILLED)

    return cleaned

def extract_text(digit_images):
    """
    Cleans each digit image and performs OCR. Returns the combined reading.
    Also prints which segment is read as which digit.
    """
    meter_reading = ""

    for i, digit in enumerate(digit_images):
        cleaned_digit = clean_digit(digit)

        # OCR with Tesseract
        custom_config = r'--oem 1 --psm 10 -c tessedit_char_whitelist=0123456789'
        text = pytesseract.image_to_string(cleaned_digit, config=custom_config)
        recognized_digit = ''.join(filter(str.isdigit, text))  # Keep only digits

        # Print recognized digit for debugging
        print(f"Segment {i} recognized as: {recognized_digit if recognized_digit else '?'}")

        # Add recognized digit or '?' to final reading
        meter_reading += recognized_digit if recognized_digit else "?"

    return meter_reading


def read_water_meter(image_path):
    """
    Orchestrates the segmentation and OCR process,
    returning the final meter reading as a string.
    """
    digit_images = segment_digits(image_path)
    reading = extract_text(digit_images)
    return reading

if __name__ == "__main__":
    # Change to your actual image path
    image_path = "wm2.jpg"
    result = read_water_meter(image_path)
    print(f"Detected Water Meter Reading: {result}")

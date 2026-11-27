import cv2
import numpy as np
import matplotlib.pyplot as plt


# 1. Convert image into grayscale
def convert_to_grayscale(image):
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.copy()


# 2. Gaussian filtering
def apply_gaussian_filter(image, kernel_size=5):
    return cv2.GaussianBlur(
        image, (kernel_size, kernel_size), 0
    )


# 3. Median filtering
def apply_median_filter(image, kernel_size=5):
    return cv2.medianBlur(image, kernel_size)


# 4. Histogram equalization
def apply_histogram_equalization(image):
    return cv2.equalizeHist(image)


# 5. Binary thresholding
def apply_thresholding(image, threshold_value=127):
    _, result = cv2.threshold(
        image,
        threshold_value,
        255,
        cv2.THRESH_BINARY
    )
    return result


# 6. Image intensity analysis
def analyze_image(image):
    return {
        "Minimum Intensity": int(np.min(image)),
        "Maximum Intensity": int(np.max(image)),
        "Mean Intensity": round(float(np.mean(image)), 2),
        "Standard Deviation": round(float(np.std(image)), 2),
        "Total Pixels": int(image.size)
    }


# 7. Generate histogram
def create_histogram(image):
    fig, ax = plt.subplots(figsize=(8, 3))

    ax.hist(
        image.ravel(),
        bins=256,
        range=(0, 256)
    )

    ax.set_title("Grayscale Intensity Histogram")
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Frequency")

    fig.tight_layout()

    return fig
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image in grayscale
image = cv2.imread('it.jpeg', cv2.IMREAD_GRAYSCALE)

if image is None:
    print("Image not found!")
    exit()

# 1. Negative
negative = 255 - image

# 2. Log Transformation
c1 = 255 / np.log(1 + np.max(image))
log_img = c1 * np.log(1 + image.astype(np.float32))
log_img = np.uint8(log_img)

# 3. Gamma Transformation
gamma = 0.6
c2 = 255 / (np.max(image) ** gamma)
gamma_img = c2 * (image.astype(np.float32) ** gamma)
gamma_img = np.uint8(gamma_img)

# Collect and display results
results = [
    ('1. Original', image),
    ('2. Negative', negative),
    ('3. Log Transform', log_img),
    (f'4. Gamma (γ={gamma})', gamma_img)
]

plt.figure(figsize=(12, 8))
for i, (title, img_data) in enumerate(results, 1):
    plt.subplot(2, 2, i)
    plt.imshow(img_data, cmap='gray')
    plt.title(title, fontsize=10)
    plt.axis('off')

plt.subplots_adjust(wspace=0.25, hspace=0.4)
plt.show()
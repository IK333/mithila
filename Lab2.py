import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image in grayscale
image = cv2.imread('it.jpeg', cv2.IMREAD_GRAYSCALE)

if image is None:
    print("Image not found!")
    exit()

# 4. Contrast Stretching
a1, b1 = 60, 0
a2, b2 = 150, 255
contrast = np.zeros_like(image)

for r in range(256):
    if r < a1:
        contrast[image == r] = (b1 / a1) * r
    elif r < a2:
        contrast[image == r] = ((b2 - b1) / (a2 - a1)) * (r - a1) + b1
    else:
        contrast[image == r] = ((255 - b2) / (255 - a2)) * (r - a2) + b2
contrast = np.uint8(contrast)

# 5. Gray Level Slicing (with background)
low, high = 90, 170
gray_slice = image.copy()
gray_slice[(image >= low) & (image <= high)] = np.max(image)

# Collect and display results
results = [
    ('1. Original', image),
    ('2. Contrast Stretching', contrast),
    ('3. Gray Level Slicing', gray_slice)
]

plt.figure(figsize=(12, 8))
for i, (title, img_data) in enumerate(results, 1):
    plt.subplot(1, 3, i)
    plt.imshow(img_data, cmap='gray')
    plt.title(title, fontsize=10)
    plt.axis('off')

plt.subplots_adjust(wspace=0.25, hspace=0.4)
plt.show()

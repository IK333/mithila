import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('cat1.jpeg', cv2.IMREAD_GRAYSCALE)
if img is None:
    print("Error: Image not found!")
    exit()

r, c = img.shape
tp = r * c  # total pixels

# Compute histogram
h = np.zeros(256, dtype=int)


for i in range(r):
    for j in range(c):
        h[img[i, j]] += 1


pdf = h / tp
cdf = np.cumsum(pdf)

# Create equalization map (0-255)
map_eq = np.round(cdf * 255).astype(np.uint8)

# Apply mapping to original image
img_eq = map_eq[img]  # vectorized mapping


# Compute histogram of equalized image
h_eq = np.zeros(256, dtype=int)

for m in range(r):
    for n in range(c):
        h_eq[img_eq[m, n]] += 1


plt.figure(figsize=(12,6))

plt.subplot(2,2,1)
plt.imshow(img, cmap='gray')
plt.title("Original")
#plt.axis('off')

plt.subplot(2,2,2)
plt.imshow(img_eq, cmap='gray')
plt.title("Equalized")
plt.axis('off')

plt.subplot(2,2,3)
plt.bar(range(256), h, color='gray')
plt.title("Original Histogram")
plt.xlabel("Intensity")
plt.ylabel("Frequency")

plt.subplot(2,2,4)
plt.bar(range(256), h_eq, color='gray')
plt.title("Equalized Histogram")
plt.xlabel("Intensity")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()



import cv2
import numpy as np
import matplotlib.pyplot as plt

# --- Read image (grayscale) --         
img = cv2.imread('it.jpeg', cv2.IMREAD_GRAYSCALE)
if img is None:
    exit()

row,col = img.shape
h = np.zeros(256,int)
for i in range(row):
    for j in range(col):
        val = img[i,j]
        h[val] += 1

plt.figure(figsize=(8,5))
plt.subplot(1,2,1)
plt.imshow(img,cmap='gray')
plt.title("Original Image")
plt.axis('off')

plt.subplot(1,2,2)
plt.bar(range(256),h,color='blue')
plt.title("Histogram")
plt.xlabel('Intensity')
plt.ylabel('Frequency')
plt.xticks(np.arange(0,255,25))

plt.tight_layout()
plt.show()
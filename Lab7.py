# Using predefined mask (with slicing)
import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np

# Read grayscale image
img = cv.imread('cat1.jpeg', cv.IMREAD_GRAYSCALE)
if img is None:
    print("Error : No image loaded")
    exit()

h, w = img.shape

# Define masks (as NumPy arrays for easy element-wise ops)
mean_mask = np.array([[1,1,1],
                      [1,1,1],
                      [1,1,1]])

gauss_mask = np.array([[1,2,1],
                       [2,4,2],
                       [1,2,1]])

lap_mask = np.array([[0,-1,0],
                     [-1,4,-1],
                     [0,-1,0]])

sobel_x = np.array([[-1,0,1],
                    [-2,0,2],
                    [-1,0,1]])

sobel_y = np.array([[-1,-2,-1],
                    [ 0, 0, 0],
                    [ 1, 2, 1]])

# Padding
pad = 1
padded = np.pad(img.astype(int), ((pad,pad),(pad,pad)), mode='constant', constant_values=0)

# Initialize output images
mean_img = np.zeros_like(img)
gauss_img = np.zeros_like(img)
lap_img = np.zeros_like(img)
sobel_img = np.zeros_like(img)

# Mean filter (using slicing)
for i in range(h):
    for j in range(w):
        region = padded[i:i+3, j:j+3]
        mean_img[i, j] = np.sum(region * mean_mask) // 9

# Gaussian filter (using slicing)
for i in range(h):
    for j in range(w):
        region = padded[i:i+3, j:j+3]
        gauss_img[i, j] = np.sum(region * gauss_mask) // 16

# Laplacian filter (using slicing)
for i in range(h):
    for j in range(w):
        region = padded[i:i+3, j:j+3]
        s = np.sum(region * lap_mask)
        val = img[i, j] - s
        val = np.clip(val, 0, 255)  # Clamp between 0–255
        lap_img[i, j] = val

# Sobel filter (using slicing)
for i in range(h):
    for j in range(w):
        region = padded[i:i+3, j:j+3]
        gx = np.sum(region * sobel_x)
        gy = np.sum(region * sobel_y)
        val = int(np.sqrt(gx**2 + gy**2))
        sobel_img[i, j] = np.clip(val, 0, 255)

# Display results
titles = ['Original Image (Grayscale)', 'Mean', 'Gaussian', 'Laplacian', 'Sobel']
images = [img, mean_img, gauss_img, lap_img, sobel_img]

plt.figure(figsize=(12,6))
for i in range(5):
    plt.subplot(2,3,i+1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i], fontsize=15, pad=12)
    plt.axis('off')
plt.tight_layout()
plt.subplots_adjust(wspace=0.3, hspace=0.4)
plt.show()

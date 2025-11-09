import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

img = cv.imread('cat2.jpeg')
if img is None:
    print("Error : No image is loaded")
    exit()

gray = cv.cvtColor(img,cv.COLOR_BGR2GRAY)
row,col = gray.shape
thresh = 127
b_img = np.zeros_like(gray)
for i in range(row):
    for j in range(col):
        if gray[i,j] > thresh:
            b_img[i,j] = 255
        else:
            b_img[i,j] = 0

rgb = cv.cvtColor(img,cv.COLOR_BGR2RGB)
plt.figure(figsize=(10,6))
plt.subplot(1,2,1)
plt.imshow(gray,cmap='gray')
plt.title("Original Image",fontsize=10,pad=10)
plt.axis('off')

plt.subplot(1,2,2)
plt.imshow(b_img,cmap='gray')
plt.title("Binary Image",fontsize=10,pad=10)
plt.axis('off')
plt.show()

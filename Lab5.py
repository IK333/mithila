# manual iplementation RGB format
import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np

img1 = cv.imread('cat1.jpeg')
img2 = cv.imread('cat2.jpeg')
if img1 is None or img2 is None:
    print("Error : No images are loaded")
    exit()

img2 = cv.resize(img2,(img1.shape[1],img1.shape[0]))

img1_f = img1.astype(np.float32)
img2_f = img2.astype(np.float32)

add = np.zeros_like(img1)
sub = np.zeros_like(img1)
mul = np.zeros_like(img1)
div = np.zeros_like(img1)
avg = np.zeros_like(img1)

and_img = np.zeros_like(img1)
or_img = np.zeros_like(img1)
xor_img = np.zeros_like(img1)
not_img1 = np.zeros_like(img1)
not_img2 = np.zeros_like(img1)

row,col,ch = img1.shape
for i in range(row):
    for j in range(col):
        for k in range(ch):
            val = img1_f[i,j,k] + img2_f[i,j,k]
            add[i,j,k] = 255 if val>255 else int(val)

            val = img1_f[i,j,k] - img2_f[i,j,k]
            sub[i,j,k] = 0 if val<0 else int(val)

            val = (img1_f[i,j,k] * img2_f[i,j,k]) / 255.0
            mul[i,j,k] = 255 if val>255 else int(val)

            val = img1_f[i,j,k] / (img2_f[i,j,k] + 1e-5)
            val = val if val<255 else 255
            div[i,j,k] = int(val)

            val = (img1_f[i,j,k] + img2_f[i,j,k]) /2.0
            avg[i,j,k] = int(val)

            # Logical
            a,b = int(img1[i,j,k]),int(img2[i,j,k])

            c = 0
            for bit in range(8):
                c |= (((a>>bit) & 1) & ((b>>bit) & 1)) << bit
                and_img[i,j,k] = c
            
            c = 0
            for bit in range(8):
                c |= (((a>>bit) & 1) | ((b>>bit) & 1)) << bit
                or_img[i,j,k] = c
            
            c = 0
            for bit in range(8):
                c |= (((a>>bit) & 1) ^ ((b>>bit) & 1)) << bit
                xor_img[i,j,k] = c
            
            not_img1[i,j,k] = 255 - a
            not_img2[i,j,k] = 255 - b

def rgb(img) : return cv.cvtColor(img,cv.COLOR_BGR2RGB)
t = [(rgb(img1),"Original Image 1"),
    (rgb(img2),"Original Image 2"),
    (rgb(add),"Added Image"),
    (rgb(sub),"Subtracted Image"),
    (rgb(mul),"Multiplied Image"),
    (rgb(div),"Divided Image"),
    (rgb(avg),"Average Image"),
    (rgb(and_img),"AND Image"),
    (rgb(or_img),"OR Image"),
    (rgb(xor_img),"X-OR Image"),
    (rgb(not_img1),"NOT Image 1"),
    (rgb(not_img2),"NOT Image 2")]

plt.figure(figsize=(22,14))
for i,(images,titles) in enumerate(t,1):
    plt.subplot(4,3,i)
    plt.imshow(images)
    plt.title(titles,fontsize=10,pad=8)
    plt.axis('off')

plt.show()


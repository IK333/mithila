import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np

img = cv.imread('cat1.jpeg',cv.IMREAD_GRAYSCALE)
if img is None:
    print("Error")
    exit()

thres = 127
A = np.zeros_like(img,dtype=np.uint8)
A[img>thres] = 255
A[img<=thres] = 0

print("Enter size of structuring element :")
n = int(input())
print("Chhose Shape :\n1.Square \n2.Cross \n3.Custom")
choice = int(input("Enter choice 1/2/3 : "))

if choice == 1:
    B = np.ones((n,n), dtype=np.uint8)
elif choice == 2:
    B = np.zeros((n,n),dtype=np.uint8)
    center = n//2
    B[:,center] = 1
    B[center,:] = 1
elif choice == 3:
    print(f"Enter {n} rows and {n} columns(1 for active, 0 for inactive)")
    val = []
    for i in range(n):
        row = list(map(int,input(f"Row {i+1} : ").split()))
        val.append(row)
    B = np.array(val,dtype=np.uint8)
else:
    print("Invalid choice! Default square shape is using")
    B = np.ones((n,n),dtype=np.uint8)

bh,bw = B.shape
row,col = A.shape
A_eroded = np.zeros_like(A,dtype=np.uint8)
pad_h,pad_w = bh//2,bw//2
padded = np.pad(A,((pad_h,pad_h),(pad_w,pad_w)),mode='constant',constant_values=0)

for i in range(row):
    for j in range(col):
        region = padded[i:i+bh,j:j+bw]
        if np.all(region[B==1] == 255):
            A_eroded[i,j] = 255
        else:
            A_eroded[i,j] = 0

boundary = np.zeros_like(A,dtype=np.uint8)
boundary[(A==255) & (A_eroded==0)] = 255

plt.figure(figsize=(12,6))

plt.subplot(1,2,1)
plt.title("Original (binary)",fontsize=15,pad=12)
plt.imshow(A, cmap='gray')
plt.axis('off')

plt.subplot(1,2,2)
plt.title("Morphological Boundary β(A)",fontsize=15,pad=12)
plt.imshow(boundary, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.subplots_adjust(wspace=0.3, hspace=0.4)


plt.show()

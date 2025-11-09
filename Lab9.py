import cv2
import numpy as np
import heapq
import matplotlib.pyplot as plt

# Step 1: Read grayscale image
img = cv2.imread('Car2.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    print("Error: Image not found!")
    exit()

# Step 2: Count pixel frequencies
pixels = img.flatten()
freq = {}
for p in pixels:
    freq[int(p)] = freq.get(int(p), 0) + 1

# Step 3: Build Huffman tree
heap = [[w, [sym, ""]] for sym, w in freq.items()]
heapq.heapify(heap)

while len(heap) > 1:
    low = heapq.heappop(heap)
    high = heapq.heappop(heap)
    for pair in low[1:]:
        pair[1] = "0" + pair[1]
    for pair in high[1:]:
        pair[1] = "1" + pair[1]
    heapq.heappush(heap, [low[0] + high[0]] + low[1:] + high[1:])

codes = {sym: code for sym, code in heap[0][1:]}  # pixel → code

# Step 4: Encode image
encoded = "".join(codes[int(p)] for p in pixels)

# Step 5: Decode image
decode_map = {code: sym for sym, code in codes.items()}
decoded_pixels = []
current = ""
for bit in encoded:
    current += bit
    if current in decode_map:
        decoded_pixels.append(decode_map[current])
        current = ""

decoded_img = np.array(decoded_pixels, dtype=np.uint8).reshape(img.shape)

# Step 6: Compression results
orig_bits = len(pixels) * 8
comp_bits = len(encoded)
ratio = orig_bits / comp_bits
saved = (1 - comp_bits / orig_bits) * 100

print(f"Original bits: {orig_bits:,}")
print(f"Compressed bits: {comp_bits:,}")
print(f"Compression ratio: {ratio:.2f}x")
print(f"Space saved: {saved:.1f}%")

print("\nSample Huffman codes:")
for i, (pix, code) in enumerate(list(codes.items())[:5]):
    print(f"Pixel {pix:3d} → {code}")

# Step 7: Display results
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(decoded_img, cmap='gray')
plt.title("Decoded Image")
plt.axis("off")

plt.tight_layout()
plt.show()

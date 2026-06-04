import numpy as np

# Input image (5x5)
image = np.array([
    [1, 2, 3, 0, 1],
    [4, 5, 6, 1, 2],
    [7, 8, 9, 2, 3],
    [1, 2, 3, 4, 5],
    [6, 7, 8, 9, 0]
])

# Kernel / Filter (3x3)
kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
])

# Output dimensions
out_h = image.shape[0] - kernel.shape[0] + 1
out_w = image.shape[1] - kernel.shape[1] + 1

output = np.zeros((out_h, out_w))

# Convolution
for i in range(out_h):
    for j in range(out_w):
        region = image[i:i+3, j:j+3]
        output[i, j] = np.sum(region * kernel)

print(output)

# print(image[0:3,1:5]) #image[row,column]

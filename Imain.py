from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# Load image
img = Image.open('demo.jpg').resize((300, 300))  # Resize for speed
img_np = np.array(img)

# Display original
plt.imshow(img_np)
plt.title('Original Image')
plt.axis('off')
plt.show()

# Convert to grayscale using luminosity formula
def rgb_to_grayscale(df):
    return np.dot(df[..., :3], [0.299, 0.587, 0.114])

gray = rgb_to_grayscale(img_np)

plt.imshow(gray, cmap='gray')
plt.title('Grayscale Image')
plt.axis('off')
plt.show()

def blur_image(image):
    kernel = np.ones((3, 3)) / 9  # 3x3 box blur
    h, w = image.shape
    blurred = np.zeros_like(image)

    for i in range(1, h-1):
        for j in range(1, w-1):
            region = image[i-1:i+2, j-1:j+2]
            blurred[i, j] = np.sum(region * kernel)

    return blurred

blurred = blur_image(gray)

plt.imshow(blurred, cmap='gray')
plt.title('Blurred Image')
plt.axis('off')
plt.show()

def edge_detect(image):
    sobel_x = np.array([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]])

    sobel_y = np.array([[-1, -2, -1],
                        [ 0,  0,  0],
                        [ 1,  2,  1]])

    h, w = image.shape
    edges = np.zeros_like(image)

    for i in range(1, h-1):
        for j in range(1, w-1):
            region = image[i-1:i+2, j-1:j+2]
            gx = np.sum(sobel_x * region)
            gy = np.sum(sobel_y * region)
            edges[i, j] = np.sqrt(gx**2 + gy**2)

    return edges
edges = edge_detect(gray)

plt.imshow(edges, cmap='gray')
plt.title('Edge Detection')
plt.axis('off')
plt.show()

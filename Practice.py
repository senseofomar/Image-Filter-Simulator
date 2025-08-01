from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

img = Image.open('sa.jpg').resize((300, 300))
img_np = np.array(img)

plt.imshow(img_np)
plt.title('OG')
plt.axis('on')
plt.show()

def rgb2gray(image):
    return np.dot(image[...,:3], [0.299, 0.587, 0.114])

gray = rgb2gray(img_np)
plt.imshow(gray, cmap = 'gray')
plt.title('Gray')
plt.axis('on')
plt.show()

def blur(image):
    kernel =np.ones((3,3))/9
    h, w = image.shape
    blurred = np.zeros_like(image)

    for i in range(1,h-1):
        for j in range(1,w-1):
            region = image[i-1:i+2,j-1:j+2]
            blurred[i,j] = np.sum(region * kernel)
    return blurred
blurred = blur(gray)
plt.imshow(blurred, cmap = 'gray')
plt.title('Blurred')
plt.axis('on')
plt.show()

def edge(image):
    sobel_x = np.array([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1],
                        [0, 0, 0],
                        [1, 2, 1]])
    h, w = image.shape
    edge = np.zeros_like(image)

    for i in range(1,h-1):
        for j in range(1,w-1):
            region = image[i-1:i+2,j-1:j+2]
            gx = np.sum(sobel_x * region)
            gy = np.sum(sobel_y * region)
            edge[i, j] = np.sqrt(gx ** 2 + gy ** 2)

    return edge

edges = edge(gray)

plt.imshow(edges, cmap='gray')
plt.title('Edge Detection')
plt.axis('off')
plt.show()

def invert_image(image):
    return 255 - image

inverted = invert_image(gray)

plt.imshow(inverted, cmap='gray')
plt.title('Inverted Image')
plt.axis('off')
plt.show()


def emboss_image(image):
    kernel = np.array([[-2, -1, 0],
                       [-1, 1, 1],
                       [0, 1, 2]])

    h, w = image.shape
    embossed = np.zeros_like(image)

    for i in range(1, h - 1):
        for j in range(1, w - 1):
            region = image[i - 1:i + 2, j - 1:j + 2]
            embossed[i, j] = np.clip(np.sum(region * kernel) + 128, 0, 255)

    return embossed


embossed = emboss_image(gray)

plt.imshow(embossed, cmap='gray')
plt.title('Embossed Image')
plt.axis('off')
plt.show()

def sepia_filter(image):
    sepia = np.array([[0.393, 0.769, 0.189],
                      [0.349, 0.686, 0.168],
                      [0.272, 0.534, 0.131]])

    sepia_img = image @ sepia.T
    sepia_img = np.clip(sepia_img, 0, 255)
    return sepia_img.astype(np.uint8)

sepia = sepia_filter(img_np)

plt.imshow(sepia)
plt.title('Sepia Filter')
plt.axis('off')
plt.show()

def cool_filter(image):
    result = image.copy()
    result[..., 2] = np.clip(result[..., 2] + 40, 0, 255)  # Increase Blue
    result[..., 1] = np.clip(result[..., 1] - 10, 0, 255)  # Slightly reduce Green
    return result

cool = cool_filter(img_np)

plt.imshow(cool)
plt.title('Cool Filter')
plt.axis('off')
plt.show()


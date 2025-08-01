from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

from Practice import gray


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


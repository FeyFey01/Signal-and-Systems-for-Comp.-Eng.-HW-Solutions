#  820220313-Rahim Yavuz Turan
#  820220332-Feyza Nur Keleş
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d

def RMSE(im1, im2):
    assert im1.shape == im2.shape, "shape mismatch"
    N = im1.shape[0] * im1.shape[1]  # Total number of pixels
    error = np.sqrt(np.sum((im1 - im2) ** 2) / N)
    return error

flower1 = plt.imread("images/flower1.tiff")
lizard = plt.imread("images/lizard.tiff")

print(f"RMSE between flower1 and lizard: {RMSE(flower1, lizard)}")

print(f"RMSE between flower1 and itself: {RMSE(flower1, flower1)}")


def gkern(size=5, sigma=1.):

    ax = np.arange(-size // 2 + 1.0, size // 2 + 1.0)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return kernel / np.sum(kernel)

high_sigma = 5
low_sigma = 1
big_kernel = 50
small_kernel = 5

kernel1 = gkern(size=small_kernel, sigma=high_sigma)  
kernel2 = gkern(size=big_kernel, sigma=low_sigma)     
kernel3 = gkern(size=big_kernel, sigma=high_sigma)    


lizard_blur1 = convolve2d(lizard, kernel1, mode='same', boundary='wrap')
lizard_blur2 = convolve2d(lizard, kernel2, mode='same', boundary='wrap')
lizard_blur3 = convolve2d(lizard, kernel3, mode='same', boundary='wrap')

plt.figure(figsize=(12, 12))
plt.subplot(2, 2, 1)
plt.imshow(lizard, cmap='gray')
plt.title('Original')
plt.axis('off')
plt.subplot(2, 2, 2)
plt.imshow(lizard_blur1, cmap='gray')
plt.title('High σ, Small Kernel')
plt.axis('off')
plt.subplot(2, 2, 3)
plt.imshow(lizard_blur2, cmap='gray')
plt.title('Low σ, Large Kernel')
plt.axis('off')
plt.subplot(2, 2, 4)
plt.imshow(lizard_blur3, cmap='gray')
plt.title('High σ, Large Kernel')
plt.axis('off')
plt.tight_layout()
plt.savefig('images/q4a_lizard_comparison.png')
plt.close()

flower2 = plt.imread("images/flower2.tiff")
sharp_kernel = gkern(size=5, sigma=2)
flower2_blurred = convolve2d(flower2, sharp_kernel, mode='same', boundary='wrap')


alpha = 2.0
beta = 1.15
flower2_sharpened = alpha * flower2 - beta * flower2_blurred


plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(flower2, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(flower2_sharpened, cmap='gray')
plt.title(f'Sharpened (α={alpha:.2f}, β={beta:.2f})')
plt.axis('off')

plt.tight_layout()
plt.savefig('images/q4a_flower_comparison.png')
plt.close()


plt.figure(figsize=(8, 8))
plt.imshow(lizard, cmap='gray')
plt.axis('off')
plt.savefig('images/q4a_lizard_original.png')
plt.close()

plt.figure(figsize=(8, 8))
plt.imshow(lizard_blur1, cmap='gray')
plt.axis('off')
plt.savefig('images/q4a_lizard_blur1.png')
plt.close()

plt.figure(figsize=(8, 8))
plt.imshow(lizard_blur2, cmap='gray')
plt.axis('off')
plt.savefig('images/q4a_lizard_blur2.png')
plt.close()

plt.figure(figsize=(8, 8))
plt.imshow(lizard_blur3, cmap='gray')
plt.axis('off')
plt.savefig('images/q4a_lizard_blur3.png')
plt.close()

plt.figure(figsize=(8, 8))
plt.imshow(flower2, cmap='gray')
plt.axis('off')
plt.savefig('images/q4a_flower2_original.png')
plt.close()

plt.figure(figsize=(8, 8))
plt.imshow(flower2_sharpened, cmap='gray')
plt.axis('off')
plt.savefig('images/q4a_flower2_sharpened.png')
plt.close()

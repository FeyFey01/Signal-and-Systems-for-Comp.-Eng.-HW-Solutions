#  820220313-Rahim Yavuz Turan
#  820220332-Feyza Nur Keleş
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft2, ifft2, fftshift, ifftshift

def gkern(size=5, sigma=1.):
    ax = np.arange(-size // 2 + 1.0, size // 2 + 1.0)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return kernel / np.sum(kernel)

def RMSE(im1, im2):
    assert im1.shape == im2.shape, "shape mismatch"
    N = im1.shape[0] * im1.shape[1]  
    error = np.sqrt(np.sum((im1 - im2) ** 2) / N)
    return error

def deconvolve2d(f_hat, g):
    F_hat = fft2(f_hat)
    G = fft2(g, s=f_hat.shape)
    epsilon = 1e-10
    F = F_hat / (G + epsilon)
    f = np.real(ifft2(F))
    return f

space1_blur = np.load("./images/space1_blur.npy")
space1_ideal = plt.imread("./images/space1.tiff")

best_RMSE = np.inf
best_sigma = None
best_kernel_size = None
best_kernel = None


for kernel_size in range(1, 26, 2):  
    for sigma in np.linspace(0, 10, 50):
        kernel = gkern(size=kernel_size, sigma=sigma)
        
        deconvolved_image = deconvolve2d(space1_blur, kernel)
        
        current_RMSE = RMSE(deconvolved_image, space1_ideal)
    
        if current_RMSE < best_RMSE:
            best_RMSE = current_RMSE
            best_sigma = sigma
            best_kernel_size = kernel_size
            best_kernel = kernel

meas_RMSE = RMSE(space1_blur, space1_ideal)
print("Original RMSE: " + str(round(meas_RMSE, 3)))
print("Best RMSE: " + str(round(best_RMSE, 3)))
print("Best Sigma: " + str(best_sigma))
print("Best Kernel Size: " + str(best_kernel_size))
ratio = meas_RMSE / best_RMSE
print("Fourier deconvolution is {0} better in terms of RMSE.".format(round(ratio, 3)))

plt.figure(figsize=(15, 8))
plt.subplot(1, 3, 1)
plt.imshow(space1_blur, cmap="gray")
plt.title("Original Space Image")
plt.subplot(1, 3, 2)
plt.imshow(deconvolve2d(space1_blur, best_kernel), cmap="gray")
plt.title("Deconvolved Space Image")
plt.subplot(1, 3, 3)
plt.imshow(space1_ideal, cmap="gray")
plt.title("Manually Reconstructed Image")
plt.savefig("./images/q4b_deconvolution_results_space1.png")
plt.close()

space2_blur = np.load("./images/space2_blur.npy")
plt.figure(figsize=(15, 8))
plt.subplot(1, 2, 1)
plt.imshow(space2_blur, cmap="gray")
plt.title("Blur Image #2")
plt.subplot(1, 2, 2)
plt.imshow(deconvolve2d(space2_blur, best_kernel), cmap="gray")
plt.title("Deconvolved Image #2")
plt.savefig("./images/q4b_deconvolution_results_space2.png")
plt.close()

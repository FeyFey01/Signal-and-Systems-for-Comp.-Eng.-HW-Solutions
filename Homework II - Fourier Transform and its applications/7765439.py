#  820220313-Rahim Yavuz Turan
#  820220332-Feyza Nur Keleş
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def load_and_prepare_image(path):
    img = Image.open(path).convert('L')  # Convert to grayscale
    return np.array(img)

def calculate_cutoff_freq(fft_img, energy_threshold=0.987):

    power = np.abs(fft_img)**2
    total_energy = np.sum(power)
    

    sorted_power = np.sort(power.flatten())[::-1]
    cumsum_power = np.cumsum(sorted_power)
    
    threshold_idx = np.where(cumsum_power >= total_energy * energy_threshold)[0][0]
    
    return np.sqrt(threshold_idx / np.pi)

def create_circular_mask(h, w, radius):
    center = (h//2, w//2)
    Y, X = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((X - center[1])**2 + (Y - center[0])**2)
    
    low_mask = dist_from_center <= radius
    high_mask = ~low_mask
    return low_mask, high_mask

def separate_frequencies(img, cutoff_radius):
    fft_img = np.fft.fftshift(np.fft.fft2(img))
    h, w = img.shape
    low_mask, high_mask = create_circular_mask(h, w, cutoff_radius)
    
    low_freq = fft_img * low_mask
    high_freq = fft_img * high_mask
    
    return low_freq, high_freq

def reconstruct_image(freq_components):
    return np.abs(np.fft.ifft2(np.fft.ifftshift(freq_components)))


man_img = load_and_prepare_image('images/man.png')
woman_img = load_and_prepare_image('images/woman.png')
boat_img = load_and_prepare_image('images/boat.png')
lighthouse_img = load_and_prepare_image('images/lighthouse.png')

man_fft = np.fft.fftshift(np.fft.fft2(man_img))
cutoff_radius = calculate_cutoff_freq(man_fft)

man_low, man_high = separate_frequencies(man_img, cutoff_radius)
woman_low, woman_high = separate_frequencies(woman_img, cutoff_radius)

man_woman = reconstruct_image(man_low + woman_high)
woman_man = reconstruct_image(woman_low + man_high)

boat_fft = np.fft.fft2(boat_img)
lighthouse_fft = np.fft.fft2(lighthouse_img)

lighthouse_amp = np.abs(lighthouse_fft)
boat_phase = np.angle(boat_fft)

combined = lighthouse_amp * np.exp(1j * boat_phase)
mixed_image = np.abs(np.fft.ifft2(combined))

boat_fft_dc = np.fft.fftshift(np.fft.fft2(boat_img))
h, w = boat_img.shape
boat_fft_dc[h//2, w//2] = 0  # Remove DC component
boat_no_dc = np.abs(np.fft.ifft2(np.fft.ifftshift(boat_fft_dc)))

boat_spatial_dc = boat_img - np.mean(boat_img)

plt.figure(figsize=(6, 6))
plt.imshow(man_img, cmap='gray')
plt.title('Original Man')
plt.axis('off')
plt.savefig('images/q3_original_man.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(6, 6))
plt.imshow(woman_img, cmap='gray')
plt.title('Original Woman')
plt.axis('off')
plt.savefig('images/q3_original_woman.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(6, 6))
plt.imshow(boat_img, cmap='gray')
plt.title('Original Boat')
plt.axis('off')
plt.savefig('images/q3_original_boat.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(6, 6))
plt.imshow(lighthouse_img, cmap='gray')
plt.title('Original Lighthouse')
plt.axis('off')
plt.savefig('images/q3_original_lighthouse.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(6, 6))
plt.imshow(np.abs(np.fft.ifft2(np.fft.ifftshift(man_low))), cmap='gray')
plt.title('Man Low Frequencies')
plt.axis('off')
plt.savefig('images/q3_man_low_freq.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(6, 6))
plt.imshow(np.abs(np.fft.ifft2(np.fft.ifftshift(woman_low))), cmap='gray')
plt.title('Woman Low Frequencies')
plt.axis('off')
plt.savefig('images/q3_woman_low_freq.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(6, 6))
plt.imshow(np.abs(np.fft.ifft2(np.fft.ifftshift(man_high))), cmap='gray')
plt.title('Man High Frequencies')
plt.axis('off')
plt.savefig('images/q3_man_high_freq.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(6, 6))
plt.imshow(np.abs(np.fft.ifft2(np.fft.ifftshift(woman_high))), cmap='gray')
plt.title('Woman High Frequencies')
plt.axis('off')
plt.savefig('images/q3_woman_high_freq.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(6, 6))
plt.imshow(man_woman, cmap='gray')
plt.title('Man Low + Woman High')
plt.axis('off')
plt.savefig('images/q3_man_low_woman_high.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(6, 6))
plt.imshow(woman_man, cmap='gray')
plt.title('Woman Low + Man High')
plt.axis('off')
plt.savefig('images/q3_woman_low_man_high.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(6, 6))
plt.imshow(mixed_image, cmap='gray')
plt.title('Boat Phase + Lighthouse Amplitude')
plt.axis('off')
plt.savefig('images/q3_boat_lighthouse_mix.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(6, 6))
plt.imshow(boat_no_dc, cmap='gray')
plt.title('Boat - DC (Frequency Domain)')
plt.axis('off')
plt.savefig('images/q3_boat_no_dc_freq.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(6, 6))
plt.imshow(boat_spatial_dc, cmap='gray')
plt.title('Boat - DC (Spatial Domain)')
plt.axis('off')
plt.savefig('images/q3_boat_no_dc_spatial.png', dpi=300, bbox_inches='tight')
plt.close()

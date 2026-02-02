#  820220313-Rahim Yavuz Turan
#  820220332-Feyza Nur Keleş
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

fs, data = wavfile.read("wavs/TakeOnMe.wav")

n_sec = 5
data_crop = data[:n_sec * fs, :]

data_crop_float = data_crop.astype(np.float64) / np.iinfo(data_crop.dtype).max

n = np.linspace(0, n_sec, int(fs * n_sec))

noise_freq = 12543

noise = 0.3 * np.sin(noise_freq * 2 * np.pi * n)

noisy_song = data_crop_float.copy()
noisy_song[:, 1] = noisy_song[:, 1] + noise

freq = np.fft.fftfreq(n.shape[-1], 1/fs)

fft_crop = np.fft.fft(data_crop_float, axis=0)

fft_noisy = np.fft.fft(noisy_song, axis=0)

fft_noise = np.fft.fft(noise)

plt.figure(figsize=(12, 10))

plt.subplot(3, 2, 1)
plt.plot(freq[:len(freq)//2], np.abs(fft_crop[:len(freq)//2, 0]))
plt.title('Original Song FFT - Left Channel')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Magnitude')

plt.subplot(3, 2, 2)
plt.plot(freq[:len(freq)//2], np.abs(fft_crop[:len(freq)//2, 1]))
plt.title('Original Song FFT - Right Channel')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Magnitude')

plt.subplot(3, 2, 3)
plt.plot(freq[:len(freq)//2], np.abs(fft_noisy[:len(freq)//2, 0]))
plt.title('Noisy Song FFT - Left Channel')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Magnitude')

plt.subplot(3, 2, 4)
plt.plot(freq[:len(freq)//2], np.abs(fft_noisy[:len(freq)//2, 1]))
plt.title('Noisy Song FFT - Right Channel (with noise)')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Magnitude')

plt.subplot(3, 1, 3)
plt.plot(freq[:len(freq)//2], np.abs(fft_noise[:len(freq)//2]))
plt.title('Noise FFT')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Magnitude')

plt.tight_layout()
plt.savefig('fft_plots.png')
plt.close()

noisy_song_int16 = np.int16(noisy_song / np.max(np.abs(noisy_song)) * np.iinfo(np.int16).max)
wavfile.write("wavs/q2b_noisy_song.wav", fs, noisy_song_int16)

Y = fft_noisy.copy()

noise_fft = np.fft.fft(noise)

noise_fft_stereo = np.zeros_like(Y)
noise_fft_stereo[:, 1] = noise_fft

Y = Y - noise_fft_stereo

filtered_song = np.real(np.fft.ifft(Y, axis=0))

filtered_song = filtered_song / np.max(np.abs(filtered_song))

filtered_song_int16 = np.int16(filtered_song * np.iinfo(np.int16).max)
wavfile.write("wavs/q2b_filtered_song.wav", fs, filtered_song_int16)

plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
fft_filtered = np.fft.fft(filtered_song, axis=0)
plt.plot(freq[:len(freq)//2], np.abs(fft_filtered[:len(freq)//2, 1]))
plt.title('Filtered Song FFT - Right Channel')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Magnitude')

plt.subplot(1, 2, 2)
zoom_range = 1000
zoom_min = max(0, noise_freq - zoom_range)
zoom_max = noise_freq + zoom_range
zoom_min_idx = np.argmin(np.abs(freq - zoom_min))
zoom_max_idx = np.argmin(np.abs(freq - zoom_max))

plt.plot(freq[zoom_min_idx:zoom_max_idx], np.abs(fft_noisy[zoom_min_idx:zoom_max_idx, 1]), label='Noisy')
plt.plot(freq[zoom_min_idx:zoom_max_idx], np.abs(fft_filtered[zoom_min_idx:zoom_max_idx, 1]), label='Filtered')
plt.title('Zoomed FFT around Noise Frequency')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Magnitude')
plt.legend()

plt.tight_layout()
plt.savefig('images/q2b_filtered_fft.png')
plt.close() 
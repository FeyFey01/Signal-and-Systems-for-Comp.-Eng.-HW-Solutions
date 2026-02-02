#  820220313-Rahim Yavuz Turan
#  820220332-Feyza Nur Keleş
import numpy as np
import sounddevice as sd
from scipy.io import wavfile
import matplotlib.pyplot as plt


fs, data = wavfile.read("wavs/TakeOnMe.wav")

# Crop the song
n_sec_echo = 10
data_crop = data[:n_sec_echo * fs, :]

data_crop_float = data_crop.astype(np.float64) / np.iinfo(data_crop.dtype).max 

def transmit(x, alpha, k):
    
    num_samples, num_channels = x.shape

    h_len = k + 1
    h = np.zeros(h_len)
    h[0] = 1.0
    h[k] = alpha

    y = np.zeros((num_samples + k, num_channels))

    for i in range(num_channels):
        y[:, i] = np.convolve(x[:, i], h, mode='full')[:num_samples + k] # Ensure correct length

    return y

def deconvolve(y_echo, h_orig, original_signal_len):

    num_samples_echo, num_channels = y_echo.shape


    h_padded = np.zeros(num_samples_echo)
    h_padded[:len(h_orig)] = h_orig

    x_reconstructed = np.zeros_like(y_echo, dtype=np.float64)

    for i in range(num_channels):
        Y_echo_fft = np.fft.fft(y_echo[:, i])
        H_fft = np.fft.fft(h_padded)

        epsilon = 1e-10
        X_reconstructed_fft = Y_echo_fft / (H_fft + epsilon)

        x_reconstructed_channel = np.fft.ifft(X_reconstructed_fft)

        x_reconstructed[:, i] = np.real(x_reconstructed_channel)[:num_samples_echo]

    return x_reconstructed[:original_signal_len, :]


def cancel_echo(x_echo, alpha, k):
    h_len = k + 1
    h = np.zeros(h_len)
    h[0] = 1.0
    h[k] = alpha

    original_signal_len = x_echo.shape[0] - k
    return deconvolve(x_echo, h, original_signal_len)


alpha_echo = 0.8
k_echo = 2 * fs  


x_echo = transmit(data_crop_float, alpha_echo, k_echo)

# Save echoed version

x_echo_16bits = np.int16(x_echo / np.max(np.abs(x_echo)) * np.iinfo(np.int16).max)

wavfile.write("wavs/q2a_song_with_echo.wav", fs, x_echo_16bits)


# Cancel the echo

x_recovered = cancel_echo(x_echo, alpha_echo, k_echo)

x_recovered_normalized = x_recovered / np.max(np.abs(x_recovered))
x_recovered_16bits = np.int16(x_recovered_normalized * np.iinfo(np.int16).max)

wavfile.write("wavs/q2a_song_echo_removed.wav", fs, x_recovered_16bits)


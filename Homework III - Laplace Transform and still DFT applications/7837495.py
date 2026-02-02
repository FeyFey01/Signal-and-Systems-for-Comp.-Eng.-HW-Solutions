# Rahim Yavuz Turan - 820220313
# Feyza Nur Keleş - 820220332

import numpy as np
import matplotlib.pyplot as plt
import scipy.io.wavfile as wav
import scipy.signal
import scipy.ndimage
from numpy import log10
import os

# wav folder and file names
wav_folder = 'wav'
songs = ["LastChristmas", "LeMachinisteFantome", "MrBrightside", "SeasonsInTheSun"]

def load_1D_song(path):
    fs, data = wav.read(path)
    if len(data.shape) == 2:
        data = np.mean(data, axis=1)
    return fs, data

def analyze_song_fft(song_path):
    fs, data = load_1D_song(song_path)

    seconds = 4
    samples_per_second = fs

    plt.figure(figsize=(12, 6))
    for sec in range(seconds):
        start = sec * samples_per_second
        end = (sec + 1) * samples_per_second
        song_sec = data[start:end]

        # fft
        fft_result = np.fft.fftshift(np.fft.fft(song_sec))
        magnitude = np.abs(fft_result)
        freq_axis = np.linspace(-fs/2, fs/2, len(song_sec))

        plt.subplot(2, 2, sec + 1)
        plt.plot(freq_axis, magnitude)
        plt.title(f"{os.path.basename(song_path)} - Second {sec + 1}")
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Magnitude")

    plt.tight_layout()
    plt.show()

# fft analysis
for song in songs:
    path = os.path.join(wav_folder, f"{song}.wav")
    print(f"FFT Analysis for: {song}")
    analyze_song_fft(path)


# main process: db spectrogram + peak extraction + plot
def analyze_song(path, song_label):
    fs, song = load_1D_song(path)

    # calculate spectrogram
    freq1, time1, song1_spect = scipy.signal.spectrogram(song, fs=fs, nperseg=4096)

    song1_spect_dB = 20 * log10(song1_spect + 1e-10)
    size = 2 * 25 + 1  # 51
    Amp_thd = 40

    peak_locations = scipy.ndimage.maximum_filter(song1_spect_dB, size=size, mode='constant')
    
    mask_peaks = (song1_spect_dB == peak_locations) & (song1_spect_dB > Amp_thd)
    
    freq_indices, time_indices = np.nonzero(mask_peaks)

    plt.figure(figsize=(12, 4), dpi=200)
    plt.scatter(time1[time_indices], freq1[freq_indices], zorder=99, color='k', s=5)
    plt.pcolormesh(time1, freq1, song1_spect_dB, zorder=0, cmap="jet")
    plt.ylabel('Frequency [Hz]')
    plt.xlabel('Time [sec]')
    plt.title(f"Spectrogram Peaks (for {song_label})")
    plt.xlim([0, 60])
    plt.colorbar(label="dB")
    plt.show()

for song in songs:
    path = os.path.join(wav_folder, f"{song}.wav")
    analyze_song(path,song_label = song)

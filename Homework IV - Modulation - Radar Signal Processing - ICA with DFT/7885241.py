# Feyza Nur Keleş - 820220332
# Rahim Yavuz Turan - 820220313

import numpy as np
import matplotlib.pyplot as plt
from scipy import cluster, signal
from scipy.io import wavfile
import sounddevice as sd

if 'ggplot' in plt.style.available:
    plt.style.use('ggplot')
    
def play(signal_data):
    try:
        sd.play(signal_data, blocking=True)
        
    except KeyboardInterrupt:
        print('Interrupted playback.')

def normalize_spectrum(x):
    X = np.abs(np.fft.rfft(x))
    return X/X.max()

def amodulate(baseband, carrier_freq, fs):
    t = np.arange(len(baseband)) / fs
    carrier = np.cos(2 * np.pi * carrier_freq * t)
    # AM modulation: r(t) = x(t) * cos(2πf_c*t)
    modulated = baseband * carrier
    return modulated

def ademodulate(modulated_signal, carrier_freq, fs, lpf=None):
    t = np.arange(len(modulated_signal)) / fs
    carrier = np.cos(2 * np.pi * carrier_freq * t)
    demodulated = modulated_signal * carrier
    demodulated = 2 * demodulated   
    if lpf is not None:
        demodulated = signal.lfilter(lpf, 1, demodulated)
    return demodulated

fs, stereo = wavfile.read('adam_curtis.wav')
print('Original shape:', stereo.shape)
print('Sampling frequency:', fs)
mono = np.mean(stereo, axis=1)
mono = mono.astype(np.float32) / np.iinfo(np.int16).max
sd.default.samplerate = fs
sd.default.channels = 1
print("Playing original mono signal...")
play(mono)

carrier_freq = 8000  # 8 kHz carrier frequency
modulated = amodulate(mono, carrier_freq, fs)
demodulated_no_lpf = ademodulate(modulated, carrier_freq, fs)
print("Playing demodulated signal without LPF (with replicas)...")
play(demodulated_no_lpf)

h_mono = normalize_spectrum(mono)
h_mod = normalize_spectrum(modulated)
h_demod_no_lpf = normalize_spectrum(demodulated_no_lpf)

fr_n = np.linspace(0, 0.5*fs, h_mono.size)
plt.figure(figsize=(12, 8))
plt.subplot(2, 1, 1)
plt.plot(fr_n, h_mono, label='Original Mono', color='tab:blue', alpha=0.7)
plt.plot(fr_n, h_mod, label='Amplitude-Modulated', color='tab:orange', alpha=0.7)
plt.xlabel('Frequency (Hz)')
plt.ylabel('Normalized Magnitude')
plt.title('Frequency Spectra - Original vs Modulated')
plt.legend()
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(fr_n, h_mono, label='Original Mono', color='tab:blue', alpha=0.7)
plt.plot(fr_n, h_demod_no_lpf, label='Demodulated (no LPF)', color='tab:red', alpha=0.7)
plt.xlabel('Frequency (Hz)')
plt.ylabel('Normalized Magnitude')
plt.title('Frequency Spectra - Original vs Demodulated (no LPF)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

#low-pass filter
cutoff_freq = 4000  # 4 kHz cutoff (half of carrier frequency)
numtaps = 30
lpf = signal.firwin(numtaps, cutoff_freq, fs=fs)
fr1, h_lpf = signal.freqz(lpf, fs=fs)
plt.figure(figsize=(12, 6))
plt.plot(fr1, np.abs(h_lpf), color='tab:red', linestyle='--', linewidth=2, label='Low-Pass Filter')
plt.plot(fr_n, h_mono, label='Original Mono', color='tab:blue', alpha=0.5)
plt.plot(fr_n, h_mod, label='Amplitude-Modulated', color='tab:orange', alpha=0.5)
plt.xlabel('Frequency (Hz)')
plt.ylabel('Normalized Magnitude')
plt.title('Frequency Spectra and Low-Pass Filter Response')
plt.legend()
plt.grid(True)
plt.xlim(0, 10000)  # Focus on relevant frequency range
plt.show()

# Demodulate with low-pass filter
demodulated_with_lpf = ademodulate(modulated, carrier_freq, fs, lpf)

print("Playing demodulated signal with LPF...")
play(demodulated_with_lpf)

print("\nDifference between demodulated signals:")
print("- Without LPF: Contains high-frequency replicas at 2*f_c, sounds distorted")
print("- With LPF: Removes high-frequency components, sounds cleaner and closer to original")

mse_no_lpf = np.round(np.mean((demodulated_no_lpf - mono)**2), 5)
mse_with_lpf = np.round(np.mean((demodulated_with_lpf - mono)**2), 5)
print(f"\nMean Squared Error (without LPF): {mse_no_lpf}")
print(f"Mean Squared Error (with LPF): {mse_with_lpf}")

# Plot time-domain comparison
plt.figure(figsize=(12, 10))
start_idx = 0
end_idx = min(2000, len(mono))
t_plot = np.arange(start_idx, end_idx) / fs

plt.subplot(4, 1, 1)
plt.plot(t_plot, mono[start_idx:end_idx], 'b-', label='Original Mono')
plt.ylabel('Amplitude')
plt.title('Time Domain Signals Comparison')
plt.legend()
plt.grid(True)

plt.subplot(4, 1, 2)
plt.plot(t_plot, modulated[start_idx:end_idx], 'orange', label='Modulated')
plt.ylabel('Amplitude')
plt.legend()
plt.grid(True)

plt.subplot(4, 1, 3)
plt.plot(t_plot, demodulated_no_lpf[start_idx:end_idx], 'r-', label='Demodulated (no LPF)')
plt.ylabel('Amplitude')
plt.legend()
plt.grid(True)

plt.subplot(4, 1, 4)
plt.plot(t_plot, demodulated_with_lpf[start_idx:end_idx], 'g-', label='Demodulated (with LPF)')
plt.plot(t_plot, mono[start_idx:end_idx], 'b--', alpha=0.5, label='Original (reference)')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nAnalysis Summary:")
print("="*50)
print(f"1. Carrier frequency: {carrier_freq} Hz")
print(f"2. Expected replica frequency: {2*carrier_freq} Hz")
print(f"3. LPF cutoff frequency: {cutoff_freq} Hz")
print(f"4. LPF order (numtaps): {numtaps}")
print(f"5. MSE without LPF: {mse_no_lpf}")
print(f"6. MSE with LPF: {mse_with_lpf}")
print(f"7. Improvement with LPF: {((mse_no_lpf - mse_with_lpf)/mse_no_lpf)*100:.1f}%")
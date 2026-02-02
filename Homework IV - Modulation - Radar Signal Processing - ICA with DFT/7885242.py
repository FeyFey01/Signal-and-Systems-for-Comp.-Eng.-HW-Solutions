# Feyza Nur Keleş - 820220332
# Rahim Yavuz Turan - 820220313

import numpy as np
import matplotlib.pyplot as plt

def dchirp(TW, p):
    """Generate a discrete chirp signal"""
    N = int(p * TW)
    alpha = TW / (2 * N**2)
    n = np.arange(N)
    s = np.exp(1j * 2 * np.pi * alpha * (n - N/2)**2)
    return s

def plotspec(x, Ts):
    N = len(x)
    fxs = np.fft.fft(x)
    freqs = np.fft.fftfreq(N, Ts)
    sorted_indices = np.argsort(freqs)
    freqs = freqs[sorted_indices]
    fxs = fxs[sorted_indices]
    
    plt.figure(figsize=(10, 6))
    plt.subplot(2, 1, 1)
    plt.plot(freqs/1e6, np.abs(fxs))  # Convert to MHz
    plt.xlabel('Frequency (MHz)')
    plt.ylabel('Magnitude (linear units)')
    plt.title('Magnitude Spectrum')
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(freqs/1e6, np.unwrap(np.angle(fxs)))
    plt.xlabel('Frequency (MHz)')
    plt.ylabel('Phase (rad)')
    plt.title('Phase Spectrum')
    plt.grid(True)
    plt.tight_layout()

    return fxs, freqs

T = 25e-6      
W = 2e6         
fs = 20e6      
TW = 50        
p = 10         

# Generate the chirp signal
s = dchirp(TW, p)
N = len(s)
n = np.arange(N)
Ts = 1/fs 

# Plot 1: Real part of chirp signal in time domain
plt.figure(figsize=(12, 4))
plt.plot(n, np.real(s))
plt.title('Real part of Chirp Signal')
plt.xlabel('Sample index n')
plt.ylabel('Amplitude')
plt.grid(True)
plt.show()

# Plot 2: Frequency spectrum of chirp signal
fxs_chirp, freqs_chirp = plotspec(s, Ts)
plt.show()
h = np.conj(np.flip(s))

conv_result = np.convolve(s, h, mode='same')
plt.figure(figsize=(12, 4))
plt.plot(np.arange(len(conv_result)), np.abs(conv_result))
plt.title('Autocorrelation of Chirp Signal (Time Domain Convolution)')
plt.xlabel('Sample index')
plt.ylabel('Magnitude')
plt.grid(True)
plt.show()

# Plot 4: Frequency domain multiplication
fxs_h, freqs_h = np.fft.fft(h), np.fft.fftfreq(len(h), Ts)
freq_mult = fxs_chirp * fxs_h
plt.figure(figsize=(12, 6))
plt.subplot(2, 1, 1)
sorted_indices = np.argsort(freqs_chirp)
plt.plot(freqs_chirp[sorted_indices]/1e6, np.abs(freq_mult[sorted_indices]))
plt.title('Frequency Domain Multiplication Result')
plt.xlabel('Frequency (MHz)')
plt.ylabel('Magnitude')
plt.grid(True)

plt.subplot(2, 1, 2)
time_mult_result = np.fft.ifft(freq_mult)
plt.plot(np.arange(len(time_mult_result)), np.abs(time_mult_result))
plt.title('IFFT of Frequency Domain Multiplication')
plt.xlabel('Sample index')
plt.ylabel('Magnitude')
plt.grid(True)
plt.tight_layout()
plt.show()

# Target at 1500m range
target_range = 1500 
c = 3e8  
Td = 2 * target_range / c 
delay_samples = int(Td / Ts)
# Zero-pad and shift 
total_samples = N + delay_samples
s_delayed_realistic = np.zeros(total_samples, dtype=complex)
s_delayed_realistic[delay_samples:delay_samples+N] = s
h_extended = np.zeros(total_samples, dtype=complex)
h_extended[:N] = h

# Plot 5: Delayed chirp signal
plt.figure(figsize=(12, 4))
plt.plot(np.arange(len(s_delayed_realistic)), np.real(s_delayed_realistic))
plt.title(f'Delayed Chirp Signal (Target at {target_range}m)')
plt.xlabel('Sample index')
plt.ylabel('Amplitude')
plt.grid(True)
plt.axvline(x=delay_samples, color='r', linestyle='--', label=f'Delay = {delay_samples} samples')
plt.legend()
plt.show()

# Plot 6: Matched filter output for delayed signal (time domain)
matched_output = np.convolve(s_delayed_realistic, h, mode='same')
plt.figure(figsize=(12, 4))
plt.plot(np.arange(len(matched_output)), np.abs(matched_output))
plt.title('Matched Filter Output for Delayed Signal (Time Domain)')
plt.xlabel('Sample index')
plt.ylabel('Magnitude')
plt.grid(True)
peak_idx = np.argmax(np.abs(matched_output))
plt.axvline(x=peak_idx, color='r', linestyle='--', label=f'Peak at sample {peak_idx}')
plt.legend()
plt.show()

# Plot 7: Frequency domain processing of delayed signal
fxs_delayed = np.fft.fft(s_delayed_realistic)
fxs_h_extended = np.fft.fft(h_extended)
freq_mult_delayed = fxs_delayed * fxs_h_extended
plt.figure(figsize=(12, 6))
plt.subplot(2, 1, 1)
freqs_extended = np.fft.fftfreq(total_samples, Ts)
sorted_indices = np.argsort(freqs_extended)
plt.plot(freqs_extended[sorted_indices]/1e6, np.abs(freq_mult_delayed[sorted_indices]))
plt.title('Frequency Domain Multiplication (Delayed Signal)')
plt.xlabel('Frequency (MHz)')
plt.ylabel('Magnitude')
plt.grid(True)

plt.subplot(2, 1, 2)
time_mult_delayed = np.fft.ifft(freq_mult_delayed)
plt.plot(np.arange(len(time_mult_delayed)), np.abs(time_mult_delayed))
plt.title('IFFT of Frequency Domain Multiplication (Delayed Signal)')
plt.xlabel('Sample index')
plt.ylabel('Magnitude')
plt.grid(True)
peak_idx_freq = np.argmax(np.abs(time_mult_delayed))
plt.axvline(x=peak_idx_freq, color='r', linestyle='--', label=f'Peak at sample {peak_idx_freq}')
plt.legend()
plt.tight_layout()
plt.show()


estimated_delay_samples = peak_idx - N//2 
estimated_delay_time = estimated_delay_samples * Ts
estimated_range = estimated_delay_time * c / 2

print(f"\nRange Estimation Results:")
print(f"Peak location: {peak_idx} samples")
print(f"Estimated delay: {estimated_delay_samples} samples")
print(f"Estimated delay time: {estimated_delay_time*1e6:.3f} μs")
print(f"Estimated range: {estimated_range:.1f} m")
print(f"Actual range: {target_range} m")
print(f"Range error: {abs(estimated_range - target_range):.1f} m")
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
plt.plot(n, np.real(s))
plt.title('Original Chirp Signal')
plt.xlabel('Sample index')
plt.ylabel('Real part')
plt.grid(True)

plt.subplot(2, 2, 2)
plt.plot(np.arange(len(s_delayed_realistic)), np.real(s_delayed_realistic))
plt.title('Delayed Chirp Signal')
plt.xlabel('Sample index')
plt.ylabel('Real part')
plt.grid(True)

plt.subplot(2, 2, 3)
plt.plot(np.arange(len(conv_result)), np.abs(conv_result))
plt.title('Autocorrelation (No Delay)')
plt.xlabel('Sample index')
plt.ylabel('Magnitude')
plt.grid(True)

plt.subplot(2, 2, 4)
plt.plot(np.arange(len(matched_output)), np.abs(matched_output))
plt.title('Matched Filter Output (With Delay)')
plt.xlabel('Sample index')
plt.ylabel('Magnitude')
plt.grid(True)

plt.tight_layout()
plt.show()
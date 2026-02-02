#  820220313-Rahim Yavuz Turan
#  820220332-Feyza Nur Keleş
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
import timeit, time

def dft(x):
    N = len(x)
    X = np.zeros(N, dtype=np.complex128) # output array
    ## TODO your code here ##
    for k in range(N):
        for n in range(N):
            X[k] += x[n] * np.exp(-2j * np.pi * k * n / N)

    
    # Plotting magnitude spectrum of DFT
    plt.figure(figsize=(10,4))
    plt.plot(np.abs(X))
    plt.title("Magnitude Spectrum - DFT")
    plt.xlabel("Frequency bin")
    plt.ylabel("Magnitude")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('images/q1_dft_spectrum.png')

    ## TODO your code here ##
    return X

def is_power_of_two(n):
    """Return if n is a power of 2, assuming n is a non-negative integer."""
    return n & (n - 1) == 0

def my_fft(x):
    """
    Decimation in time FFT algorithm.
    """
    N = len(x)
    X = np.zeros(N, dtype=np.complex128)
    ## TODO - your FFT implementation here ##

    # Check if N is a power of two
    if not is_power_of_two(N):
        return dft(x)

    if N <= 1:
        return x
    
    even = my_fft(x[::2])
    odd = my_fft(x[1::2])
    
    X = np.zeros(N, dtype=np.complex128)
    
    for k in range(N // 2):
        twiddle = np.exp(-2j * np.pi * k / N) * odd[k]
        X[k] = even[k] + twiddle
        X[k + N // 2] = even[k] - twiddle

    # Plotting magnitude spectrum of FFT
    plt.figure(figsize=(10,4))
    plt.plot(np.abs(X))
    plt.title("Magnitude Spectrum - FFT")
    plt.xlabel("Frequency bin")
    plt.ylabel("Magnitude")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('images/q1_fft_spectrum.png')

    ## TODO ##
    return X

data, fs = sf.read("wavs/sowhat.ogg")
n_sec =10
size= 1024
left = data[n_sec*fs:,0] # first channel
right = data[n_sec*fs:,1] #second channel
mix_lr = (left+right)/2 # adding two channel into one
mix_1024 = mix_lr[:size]
t0 = time.time()
X1=dft(mix_1024)
t1 = time.time()
print("Took {0} sec for 1024-point DFT".format(round(t1 - t0, 5)))
t0 = time.time()
X2=my_fft(mix_1024)
t1 = time.time()
print("Took {0} sec for 1024-point FFT".format(round(t1 - t0, 5)))

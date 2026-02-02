# Signals and Systems – Homework Solutions (CEN 354E)

This repository contains my **completed implementations** for multiple Signals and Systems homework assignments.  
The focus is on **practical signal processing, system analysis, and end-to-end implementations**.  
Learning that the application domains we worked on such as **BPM detection, audio similarity, and fingerprinting** are not that complicated in math side and can be implemented using relatively fundamental signal processing concepts was the most important thing about this homework.

---

## [HW2 – Fourier Transform, Audio & Image Processing](https://github.com/FeyFey01/Signal-and-Systems-for-Comp.-Eng.-HW-Solutions/tree/main/Homework%20II%20-%20Fourier%20Transform%20and%20its%20applications)

### What this implementation delivers
- **Custom DFT & FFT implementations**
  - Naive DFT: \(O(N^2)\)
  - Recursive Radix-2 FFT: \(O(N \log N)\)
  - Automatic fallback when input size is not a power of two
- **Audio signal manipulation**
  - Echo generation via convolution
  - Echo cancellation via frequency-domain deconvolution
  - Frequency-domain denoising by peak detection and removal
- **2D image frequency analysis**
  - Hybrid images (low-pass + high-pass fusion)
  - Phase vs magnitude dominance demonstration
  - DC component removal (mean brightness suppression)
- **Image restoration & enhancement**
  - Gaussian blur implementation
  - Unsharp masking for sharpening
  - 2D deconvolution with parameter search
  - RMSE reduction from **12.303 → 1.962**

---

## [HW3 – Control Systems & Audio Fingerprinting](https://github.com/FeyFey01/Signal-and-Systems-for-Comp.-Eng.-HW-Solutions/tree/main/Homework%20III%20-%20Laplace%20Transform%20and%20still%20DFT%20applications)

### What this implementation delivers
- **PID control system analysis**
  - Closed-loop system modeling
  - Step response evaluation for multiple \(K_p, K_i, K_d\)
  - Root Locus analysis
  - Lead compensator design for stability improvement
- **Audio fingerprinting system (Shazam-like)**
  - FFT & spectrogram-based feature extraction
  - Peak detection in time-frequency domain
  - Hash-based fingerprint generation
  - CSV-based fingerprint database
  - Matching and song identification from noisy / partial input

---

## [HW4 – Modulation, Radar & Biomedical Signal Processing](https://github.com/FeyFey01/Signal-and-Systems-for-Comp.-Eng.-HW-Solutions/tree/main/Homework%20IV%20-%20Modulation%20-%20Radar%20Signal%20Processing%20-%20ICA%20with%20DFT)

### What this implementation delivers
- **Amplitude Modulation (AM) system**
  - Carrier modulation & coherent demodulation
  - FIR low-pass filter design
  - MSE-based performance comparison
- **Radar signal processing**
  - LFM chirp generation
  - Matched filtering & pulse compression
  - Range estimation via time-delay detection
  - Range-Doppler Map generation for velocity estimation
- **Non-contact heart rate estimation**
  - Face detection & ROI extraction
  - RGB signal separation
  - Blind Source Separation (ICA)
  - Frequency-domain **heart rate detection**
  - Estimated **69 BPM** vs manual **72 BPM**



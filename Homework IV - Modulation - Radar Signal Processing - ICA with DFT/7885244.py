# Feyza Nur Keleş - 820220332
# Rahim Yavuz Turan - 820220332

import cv2
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import FastICA
import os
from scipy.fftpack import fft, fftfreq
from scipy.signal import welch

SEC_PER_MIN = 60
MIN_BPM = 45
MAX_BPM = 240
min_hz = MIN_BPM / SEC_PER_MIN 
max_hz = MAX_BPM / SEC_PER_MIN  

CASCADE_PATH = "haarcascade_frontalface_default.xml"
VIDEO_DIR = "./video/"
DEFAULT_VIDEO = "feyza.mp4"
DEFAULT_NPY = "data_vid.npy"
RESULTS_SAVE_DIR = "./results/"


MIN_FACE_SIZE = 100

WIDTH_FRACTION = 0.6 # Fraction of bounding box width to include in ROI
HEIGHT_FRACTION = 1

FPS = 30.02         #check your video frame per second !!!!!!!



def getROI(image, faceBox): 


    widthFrac = WIDTH_FRACTION
    heigtFrac = HEIGHT_FRACTION

    # Adjust bounding box
    (x, y, w, h) = faceBox
    widthOffset = int((1 - widthFrac) * w / 2)
    heightOffset = int((1 - heigtFrac) * h / 2)
    faceBoxAdjusted = (x + widthOffset, y + heightOffset,
        int(widthFrac * w), int(heigtFrac * h))

    # Segment

    (x, y, w, h) = faceBoxAdjusted
    backgrndMask = np.full(image.shape, True, dtype=bool)
    backgrndMask[y:y+h, x:x+w, :] = False
    
    (x, y, w, h) = faceBox

    roi = np.ma.array(image, mask=backgrndMask) # Masked array
    #print(roi.shape)
    return roi

# Sum of square differences between x1, x2, y1, y2 points for each ROI
def distance(roi1, roi2):
    return sum((roi1[i] - roi2[i])**2 for i in range(len(roi1)))

def getBestROI(frame, faceCascade, previousFaceBox):


    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    cv2.imshow('GRAY', gray)
    cv2.waitKey(1)
    faces = faceCascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE), flags=cv2.CASCADE_SCALE_IMAGE) #HAAR_SCALE_IMAGE

    roi = None
    faceBox = None

    # If no face detected, use ROI from previous frame
    if len(faces) == 0:
        print("NoNo")
        faceBox = previousFaceBox

    # if many faces detected, use one closest to that from previous frame
    elif len(faces) > 1:
        if previousFaceBox is not None:
            # Find closest
            print("is not none")
            minDist = float("inf")
            for face in faces:
                if distance(previousFaceBox, face) < minDist:
                    faceBox = face
        else:
            # Chooses largest box by area (most likely to be true face)
            maxArea = 0
            print("else")
            for face in faces:
                if (face[2] * face[3]) > maxArea:
                    faceBox = face

    # If only one face dectected, use it!
    else:
        faceBox = faces[0]


    if faceBox is not None:

        # Show rectangle
        #(x, y, w, h) = faceBox
        #cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 255), 2)

        roi = getROI(frame, faceBox)

    return faceBox, roi


# # Set up video and face tracking
# try:
#     videoFile = sys.argv[1]
# except:
#     video_data = np.load(DEFAULT_VIDEO) # TODO IF no vid file is entered load default numpy array and modify the rest accordin to that

# this part did not work the way you asked for with the given 'try except block' so i changed it to work with the npy if exists
# and if it doesnt exist, it looks for mp4 file to open

if os.path.exists(DEFAULT_NPY):
    video_data = np.load(DEFAULT_NPY)
    print(np.info(video_data))
else:
    faceCascade = cv2.CascadeClassifier(CASCADE_PATH)
    print(faceCascade.empty())

    colorSig = [] # Will store the average RGB color values in each frame's ROI
    heartRates = [] # Will store the heart rate calculated every 1 second
    previousFaceBox = None
    video_path = VIDEO_DIR + DEFAULT_VIDEO
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    print(f"Video Info - Total Frames: {frame_count}, Resolution: {frame_width}x{frame_height}, FPS: {fps}")
    while True:
        # Capture frame-by-frame
        ret, frame = cap.read()
        if not ret:
            break

        # frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE) # my video was in portrait mode
        video_array = np.array(frame)
        #print(f"Video converted to NumPy array with shape: {video_array.shape}")
        previousFaceBox, roi = getBestROI(frame, faceCascade, previousFaceBox)

        if (roi is not None) and (np.size(roi) > 0):
            colorChannels = roi.reshape(-1, roi.shape[-1])
            avgColor = colorChannels.mean(axis=0)
            colorSig.append(avgColor)


        if np.ma.is_masked(roi):
            roi = np.where(roi.mask == True, 0, roi)
        cv2.imshow('ROI', roi)
        cv2.waitKey(1)
        frame_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)


    video_data = np.array(frames)
    print(np.info(video_data))
    np.save('data_vid.npy', video_data) # save it as npy to use later if the code is restarted

    # to do the rest according to the homework

    cap.release()
    cv2.destroyAllWindows()



# check if video_data exists as 4D numpy array
if isinstance(video_data, str):
    video_data = np.load(video_data)

# separate R, G, B channels and do spatial pooling
R_signal = []
G_signal = []
B_signal = []

for frame in video_data:
    R_signal.append(np.mean(frame[:, :, 0]))
    G_signal.append(np.mean(frame[:, :, 1]))
    B_signal.append(np.mean(frame[:, :, 2]))

R_signal = np.array(R_signal)
G_signal = np.array(G_signal)
B_signal = np.array(B_signal)

# plot raw RGB signals
plt.figure(figsize=(12, 4))
plt.plot(R_signal, label='R (raw)', color='red')
plt.plot(G_signal, label='G (raw)', color='green')
plt.plot(B_signal, label='B (raw)', color='blue')
plt.title("Raw Spatially Pooled RGB Signals")
plt.xlabel("Frame")
plt.ylabel("Average Pixel Intensity")
plt.legend()
plt.tight_layout()
plt.show()

# normalize each channel to zero mean
R_norm = (R_signal - np.mean(R_signal)) / np.std(R_signal)
G_norm = (G_signal - np.mean(G_signal)) / np.std(G_signal)
B_norm = (B_signal - np.mean(B_signal)) / np.std(B_signal)

# plot normalized signals
plt.figure(figsize=(12, 4))
plt.plot(R_norm, label='R (normalized)', color='red')
plt.plot(G_norm, label='G (normalized)', color='green')
plt.plot(B_norm, label='B (normalized)', color='blue')
plt.title("Normalized RGB Signals")
plt.xlabel("Frame")
plt.ylabel("Normalized Intensity")
plt.legend()
plt.tight_layout()
plt.show()

# prepare signal matrix for ICA 
X = np.vstack([R_norm, G_norm, B_norm]).T  # Shape: (frames, 3)
# print("Data matrix for ICA shape:", X.shape)

# apply ICA
ica = FastICA(n_components=3, random_state=42)
S = ica.fit_transform(X)  # S will be shape (frames, 3)
# print("ICA output shape:", S.shape)

# plot ICA components
plt.figure(figsize=(12, 6))
for i in range(3):
    plt.plot(S[:, i], label=f'ICA Component {i+1}')
plt.title("ICA Output Signals")
plt.xlabel("Frame")
plt.ylabel("Signal Amplitude")
plt.legend()
plt.tight_layout()
plt.show()


# power Spectrum of ICA Components
n_samples = S.shape[0]
frequencies = fftfreq(n_samples, d=1/FPS) 
power_spectra = np.abs(fft(S, axis=0))**2 

# plot Power Spectra in [0.75, 4] Hz
plt.figure(figsize=(12, 6))
for i in range(3):
    mask = (frequencies >= min_hz) & (frequencies <= max_hz)
    plt.plot(frequencies[mask], power_spectra[mask, i], label=f'Component {i+1}')
plt.title("Power Spectrum of ICA Components")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power")
plt.xlim([min_hz, max_hz])
plt.legend()
plt.tight_layout()
plt.show()

# find peak frequency for each component in range
peak_freqs = []
for i in range(3):
    mask = (frequencies >= min_hz) & (frequencies <= max_hz)
    freqs = frequencies[mask]
    powers = power_spectra[mask, i]
    peak_freq = freqs[np.argmax(powers)]
    peak_freqs.append(peak_freq)

# convert to BPM
peak_bpms = np.array(peak_freqs) * SEC_PER_MIN

# plot strongest BPMs from each component
plt.figure(figsize=(6, 4))
plt.bar([f'Comp {i+1}' for i in range(3)], peak_bpms, color='coral')
plt.title("Estimated Heart Rate (BPM) per ICA Component")
plt.ylabel("Beats Per Minute (BPM)")
plt.ylim([MIN_BPM, MAX_BPM])
plt.tight_layout()
plt.show()

# print the estimated heart rates
print("Estimated BPMs from ICA components:", peak_bpms)
print("Most likely heart rate (highest peak):", round(np.max(peak_bpms)), "BPM")
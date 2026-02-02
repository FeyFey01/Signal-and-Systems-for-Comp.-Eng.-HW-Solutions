# Rahim Yavuz Turan - 820220313
# Feyza Nur Keleş - 820220332
import numpy as np
import scipy.signal
import scipy.ndimage
import hashlib
import csv
from scipy.io import wavfile
import os  
import pandas as pd  
import random
import sounddevice as sd
from scipy.io.wavfile import write
import glob

# generate hash from frequency and time values
def generate_hash(f1, f2, t1, t2, hash_length=20):
    td = t2 - t1
    h = hashlib.sha1(("%s|%s|%s" % (str(f1), str(f2), str(td))).encode("utf-8"))
    return h.hexdigest()[0:hash_length], t1

# create audio fingerprint from song
def audio_fingerprinting(song, fs):
    song = np.mean(song, axis=1) if song.ndim > 1 else song
    freq1, time1, song1_spect = scipy.signal.spectrogram(song, fs=fs, nperseg=4096)

    size = 2 * 25 + 1
    amp_thd = 40
    peak_locations = scipy.ndimage.maximum_filter(song1_spect, size=size, mode='constant')

    mask = (song1_spect == peak_locations)
    mask &= (song1_spect >= amp_thd)

    freq_indices, time_indices = np.nonzero(mask)
    times, freqs = time1[time_indices], freq1[freq_indices]

    sorted_peaks = sorted(zip(freqs, times), key=lambda x: x[1])
    hash_peak = 15
    hashes = []

    for i in range(len(sorted_peaks)):
        for j in range(1, hash_peak):
            if i + j >= len(sorted_peaks):
                break
            f1, t1 = sorted_peaks[i]
            f2, t2 = sorted_peaks[i + j]
            h, t = generate_hash(f1, f2, t1, t2)
            hashes.append((h, t))

    return hashes

# add song to database
def add_to_csv(filename):
    fs, audio = wavfile.read(filename)  
    hashes = audio_fingerprinting(audio, fs)
    with open('my_songbase.csv', mode='a', newline='', encoding='utf-8') as db_file:
        db_writer = csv.writer(db_file, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
        for hash_pair in hashes:
            db_writer.writerow([hash_pair[0], hash_pair[1], os.path.basename(filename)])


add_to_csv("wav/SeasonsInTheSun.wav")
add_to_csv("wav/LastChristmas.wav")
add_to_csv("wav/LeMachinisteFantome.wav")
add_to_csv("wav/MrBrightside.wav")

# detect song from audio
def detect(audio, fs):
    db = pd.read_csv("my_songbase.csv", header=None, names=["Hash", "time", "Song"])
    hashes = audio_fingerprinting(audio, fs)
    db_matches = db[db.Hash.isin(map(lambda x: x[0], hashes))]
    if len(db_matches) == 0:
        print("No Matches")
        return
    counts = db_matches.groupby("Song").size()
    counts = counts / counts.sum()
    return counts.idxmax(), counts.max() * 100

# load original song from database
fs, full_audio = wavfile.read("wav/SeasonsInTheSun.wav")
full_audio = np.mean(full_audio, axis=1) if full_audio.ndim > 1 else full_audio

# crop first 20 seconds
duration_sec = 20
clean_song = full_audio[:fs * duration_sec]

# add gaussian noise to song
noise = np.random.normal(0, np.sqrt(10000), clean_song.shape)
noisy_song = clean_song + noise
noisy_song = np.clip(noisy_song, -32768, 32767).astype(np.int16)  # avoid overflow

# add 5 random 2-second silences
blocked_song = clean_song.copy()
block_duration = fs * 2
for _ in range(5):
    start = random.randint(0, len(blocked_song) - block_duration)
    blocked_song[start:start + block_duration] = 0

write("wav/SeasonsInTheSun_clean.wav", fs, clean_song.astype(np.int16))
write("wav/SeasonsInTheSun_noisy.wav", fs, noisy_song.astype(np.int16))
write("wav/SeasonsInTheSun_blocked.wav", fs, blocked_song.astype(np.int16))

# test with clean song
result_clean = detect(clean_song, fs)
if result_clean:
    song_name, confidence = result_clean
    print(f"[Clean] Detected Song: {song_name} ({confidence:.2f}%)")

# test with noisy song
result_noisy = detect(noisy_song, fs)
if result_noisy:
    song_name, confidence = result_noisy
    print(f"[Noisy] Detected Song: {song_name} ({confidence:.2f}%)")

# test with blocked song
result_blocked = detect(blocked_song, fs)
if result_blocked:
    song_name, confidence = result_blocked
    print(f"[Blocked] Detected Song: {song_name} ({confidence:.2f}%)")




#### the detect and add optional part here ####

def list_wav_files():
    wav_files = glob.glob("wav/*.wav")
    for i, file in enumerate(wav_files):
        print(f"{i+1}. {os.path.basename(file)}")
    return wav_files

def menu():
    print("\n Audio Fingerprinting System ^^ ")
    with open("new_songbase.csv", "w", newline='', encoding='utf-8') as f:
        pass  # empty new file
    while True:
        print("1. Add song to NEW database (new_songbase.csv)")
        print("2. Detect song from the NEW database")
        print("3. Exit")
        choice = input("\nWhat do you want to do? (1/2/3): ")

        if choice == "1":
            print("\nAvailable .wav files:")
            wav_files = list_wav_files()
            selection = int(input("Type the number of the song to add: ")) - 1
            if 0 <= selection < len(wav_files):
                filename = wav_files[selection]
                fs, audio = wavfile.read(filename)
                hashes = audio_fingerprinting(audio, fs)
                with open('new_songbase.csv', mode='a', newline='', encoding='utf-8') as db_file:
                    db_writer = csv.writer(db_file, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
                    for hash_pair in hashes:
                        db_writer.writerow([hash_pair[0], hash_pair[1], os.path.basename(filename)])
                print(f"{os.path.basename(filename)} added to new_songbase.csv.")
            else:
                print("Invalid selection.")

        elif choice == "2":
            print("\nAvailable .wav files:")
            wav_files = list_wav_files()
            selection = int(input("Select the number of the song to detect: ")) - 1
            if 0 <= selection < len(wav_files):
                filename = wav_files[selection]
                fs, audio = wavfile.read(filename)
                db = pd.read_csv("new_songbase.csv", header=None, names=["Hash", "time", "Song"])
                hashes = audio_fingerprinting(audio, fs)
                db_matches = db[db.Hash.isin(map(lambda x: x[0], hashes))]
                if len(db_matches) == 0:
                    print("No Matches :(")
                else:
                    counts = db_matches.groupby("Song").size()
                    counts = counts / counts.sum()
                    print(f"Detected Song: {counts.idxmax()} ({counts.max() * 100:.2f}%)")
            else:
                print("Invalid selection")

        elif choice == "3":
            print("Exiting... bye")
            break

        else:
            print("Invalid choice, please select 1, 2, or 3.")

menu()
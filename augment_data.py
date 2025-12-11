import os
import random
import numpy as np
from pydub import AudioSegment, effects

# ---------------- CONFIG ----------------
INPUT_DIR = "normalised_data"
OUTPUT_DIR = "augmented_data"

# Set how many augmentations per clip
NUM_AUGMENTATIONS = 2

os.makedirs(os.path.join(OUTPUT_DIR, "ai"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "non-ai"), exist_ok=True)

# ---------------- AUGMENTATIONS ----------------

# 1. Codec re-encoding via ffmpeg
def apply_codec(audio, codec=None):
    if codec is None:
        codec = random.choice(["mp3", "ogg", "aac"])

    temp_in = "temp_in.wav"
    temp_out = "temp_out.wav"
    audio.export(temp_in, format="wav")

    if codec == "mp3":
        bitrate = random.choice(["64k", "96k", "128k", "192k"])
        os.system(f"ffmpeg -loglevel quiet -y -i {temp_in} -b:a {bitrate} {temp_out}")
    elif codec == "ogg":
        q = random.randint(1, 6)
        os.system(f"ffmpeg -loglevel quiet -y -i {temp_in} -q:a {q} {temp_out}")
    elif codec == "aac":
        bitrate = random.choice(["64k", "96k", "128k"])
        os.system(f"ffmpeg -loglevel quiet -y -i {temp_in} -b:a {bitrate} {temp_out}")

    augmented = AudioSegment.from_file(temp_out)
    os.remove(temp_in)
    os.remove(temp_out)
    return augmented

# 2. Add subtle noise
def add_noise(audio):
    """
    Add very quiet white noise (hiss) to an AudioSegment.
    db_level: how quiet the noise is relative to full scale (-50 dB is very subtle)
    """
    db_level = random.uniform(-60, -45)
    # Convert target dBFS to amplitude
    target_amp = 10 ** (db_level / 20.0)

    # Generate float32 white noise
    samples = np.random.normal(0, target_amp, len(audio.get_array_of_samples())).astype(np.float32)

    # Convert to int16 safely
    max_val = 32767  # int16 max
    samples_int = (samples * max_val).astype(np.int16)

    # Create AudioSegment from bytes
    noise_segment = audio._spawn(samples_int.tobytes())
    noise_segment = noise_segment.set_frame_rate(audio.frame_rate) \
        .set_channels(1) \
        .set_sample_width(2)  # int16

    # Overlay noise onto original audio
    return audio.overlay(noise_segment)


# 3. Add subtle reverb
def add_reverb(audio):
    delay_ms = random.randint(10, 30)
    decay_db = random.uniform(4, 8)

    echo = audio - decay_db
    echo = AudioSegment.silent(duration=delay_ms) + echo

    # Pad both to same length
    max_len = max(len(audio), len(echo))
    audio_padded = audio + AudioSegment.silent(duration=max_len - len(audio))
    echo_padded = echo + AudioSegment.silent(duration=max_len - len(echo))

    return audio_padded.overlay(echo_padded)

# ---- 4. Time stretch & pitch shift ----
# def time_pitch_shift(audio):
#     # Convert to numpy float32
#     samples = np.array(audio.get_array_of_samples()).astype(np.float32)
#     samples /= np.iinfo(audio.array_type).max
#     sr = audio.frame_rate
#
#     # Time stretch 0.98-1.02 (safer range)
#     rate = random.uniform(0.98, 1.02)
#     stretched = librosa.effects.time_stretch(samples, rate)
#
#     # Pitch shift ±0.05–0.15 semitones (very subtle)
#     shift = random.uniform(-0.15, 0.15)
#     pitched = librosa.effects.pitch_shift(stretched, sr, n_steps=shift)
#
#     # Convert back to int16
#     pitched = np.clip(pitched, -1.0, 1.0)
#     pitched = (pitched * 32767).astype(np.int16)
#
#     return AudioSegment(
#         pitched.tobytes(),
#         frame_rate=sr,
#         sample_width=2,
#         channels=audio.channels
#     )


# ---- 5. Filtering ----
# def filtering(audio):
#     lowpass_khz = random.choice([14000, 16000, 18000])
#     hp_freq = random.choice([60, 80, 120])
#
#     if random.random() < 0.5:
#         return audio.low_pass_filter(int(lowpass_khz))
#     else:
#         return audio.high_pass_filter(int(hp_freq))

# ---------------- AUGMENTATION PIPELINE ----------------
AUGMENT_FUNCTIONS = [add_reverb, apply_codec, add_noise]

def augment_audio(audio):
    n_transforms = random.randint(1, len(AUGMENT_FUNCTIONS))
    transforms = random.sample(AUGMENT_FUNCTIONS, n_transforms)
    for t in transforms:
        try:
            audio = t(audio)
            print(f"Applying transformation {t.__name__}")
        except Exception as e:
            print(f"Skipping transform {t.__name__}: {e}")
    return audio

# ---------------- PROCESS FOLDER ----------------
def process_folder(subfolder):
    input_path = os.path.join(INPUT_DIR, subfolder)
    output_path = os.path.join(OUTPUT_DIR, subfolder)
    os.makedirs(output_path, exist_ok=True)

    for fname in os.listdir(input_path):
        if not fname.lower().endswith(".wav"):
            continue

        fpath = os.path.join(input_path, fname)
        print(f"Processing {fpath}...")

        try:
            audio = AudioSegment.from_wav(fpath)

            for i in range(0, NUM_AUGMENTATIONS):
                augmented = augment_audio(audio)
                augmented = augmented.set_channels(1)
                out_name = fname.replace(".wav", f"_aug{i}.wav")
                print(f"Exporting {out_name}")
                augmented.export(os.path.join(output_path, out_name), format="wav")

        except Exception as e:
            print(f"Error processing {fname}: {e}")

# ---------------- MAIN ----------------
if __name__ == "__main__":
    process_folder("ai")
    process_folder("non-ai")
    print("Done! Finished generating augmented data!")


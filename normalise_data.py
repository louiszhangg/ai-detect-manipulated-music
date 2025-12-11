import os
from pydub import AudioSegment, effects
import random

# ---------- CONFIG ----------
RAW_AI_DIR = "raw_data/ai"
RAW_NONAI_DIR = "raw_data/non-ai"
OUTPUT_DIR = "normalised_data"
CLIP_LENGTH_MS = 30 * 1000  # 30 seconds

os.makedirs(os.path.join(OUTPUT_DIR, "AI"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "non-AI"), exist_ok=True)

# ---------- STYLE AUGMENTATION ----------
def style_randomization(audio: AudioSegment):
    """
    Randomly apply 'new' or 'old' style characteristics.
    """
    if random.random() < 0.5:
        # Old-style: lower highs, make mono
        audio = audio.low_pass_filter(random.randint(6000, 12000))
        audio = audio.set_channels(1)
    else:
        # New-style: boost highs slightly, keep stereo
        audio = audio.high_pass_filter(random.randint(100, 300))
        audio = audio.apply_gain(random.uniform(-1.5, 1.5))  # subtle gain variation
    return audio


# ---------- SPLIT + NORMALIZE AI ----------
def process_ai_file(file_path, output_subdir, clip_prefix):
    try:
        ext = os.path.splitext(file_path)[1].lower()
        audio = AudioSegment.from_file(file_path, format=ext[1:])

        # Set audio channels to one (mono)
        audio = audio.set_channels(1)

        # Normalize volume
        audio = effects.normalize(audio)

        total_ms = len(audio)
        num_full_clips = total_ms // CLIP_LENGTH_MS  # Only full 30s clips

        for i in range(num_full_clips):
            start_ms = i * CLIP_LENGTH_MS
            end_ms = start_ms + CLIP_LENGTH_MS
            clip = audio[start_ms:end_ms]

            # Apply style randomization
            clip = style_randomization(clip)

            clip_name = f"{clip_prefix}_{i + 1}.wav"
            clip.export(os.path.join(output_subdir, clip_name), format="wav")

    except Exception as e:
        print(f"Skipping {file_path}: {e}")


# ---------- PROCESS NON-AI ----------
def process_nonai_file(file_path, output_subdir):
    try:
        ext = os.path.splitext(file_path)[1].lower()
        audio = AudioSegment.from_file(file_path, format=ext[1:])

        # Set audio channels to one (mono)
        audio = audio.set_channels(1)

        # Normalize volume
        audio = effects.normalize(audio)

        # Apply style randomization
        audio = style_randomization(audio)

        clip_name = os.path.basename(file_path)
        audio.export(os.path.join(output_subdir, clip_name), format="wav")

    except Exception as e:
        print(f"Skipping {file_path}: {e}")

# ---------- PROCESS AI ----------
for filename in os.listdir(RAW_AI_DIR):
    if filename.startswith("."):
        continue  # skip hidden files like .DS_Store
    file_path = os.path.join(RAW_AI_DIR, filename)
    if os.path.isfile(file_path):
        process_ai_file(file_path, os.path.join(OUTPUT_DIR, "AI"), os.path.splitext(filename)[0])

# ---------- PROCESS NON-AI ----------
for filename in os.listdir(RAW_NONAI_DIR):
    if filename.startswith("."):
        continue  # skip hidden files
    file_path = os.path.join(RAW_NONAI_DIR, filename)
    if os.path.isfile(file_path):
        process_nonai_file(file_path, os.path.join(OUTPUT_DIR, "non-AI"))

print("Dataset processing complete!")

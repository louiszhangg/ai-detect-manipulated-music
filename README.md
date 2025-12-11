Directions to Run

1. First, download all of the requirements listed in requirements.txt. This project was created in Python 3.11.5. Use this version or a version close to it for best compatibility. Many libraries may not work if you are using a newer Python version.
2. Run download.py in order to download the files from kaggle.
3. Move the files from wherever it was downloaded into a new repository named "raw_data", and include two sub-folders named "ai" and "non-ai".
4. Run normalise_data.py in order to get normalised data. (This may take a while)
5. Run augment_data.py in order to get augmented data.
6. Finally, run model.py. (This may take a while depending on the CPU/GPU being used)
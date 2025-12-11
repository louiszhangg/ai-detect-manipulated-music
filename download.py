import kagglehub

# Download latest version
sunocaps_path = kagglehub.dataset_download("miguelcivit/sunocaps")
gtzan_path = kagglehub.dataset_download("andradaolteanu/gtzan-dataset-music-genre-classification")

print("Path to sunocaps dataset files:", sunocaps_path)
print("Path to gtzan dataset files:", gtzan_path)
import kaggle

kaggle.api.authenticate()
kaggle.api.dataset_download_files(
    'birdy654/cifake-real-and-ai-generated-synthetic-images',
    path='data/raw',
    unzip=True
)
print("Download complete!")
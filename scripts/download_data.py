import os
import zipfile
import shutil
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def download_fer2013():
    """Downloads the FER2013 dataset from Kaggle to data/raw."""
    # Ensure Kaggle credentials are set
    if "KAGGLE_API_TOKEN" not in os.environ and ("KAGGLE_USERNAME" not in os.environ or "KAGGLE_KEY" not in os.environ):
        logging.error("Kaggle API credentials not found in environment.")
        logging.error("Please export KAGGLE_USERNAME and KAGGLE_KEY or export KAGGLE_API_TOKEN.")
        return False
        
    # If the user passed KAGGLE_API_TOKEN, try to parse it if it looks like username:key, 
    # but the user gave KAGGLE_API_TOKEN=KGAT_... 
    # Actually, we can use the kaggle CLI.
    # The kaggle package uses os.environ['KAGGLE_USERNAME'] and os.environ['KAGGLE_KEY']
    # Let's set it dynamically if it's not set.
    
    # We will use kaggle command line
    dataset_name = "msambare/fer2013"
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    zip_path = raw_dir / "fer2013.zip"
    
    # The dataset from msambare is already split into train/test folders
    # Check if already downloaded
    if (raw_dir / "train").exists() and (raw_dir / "test").exists():
        logging.info("Dataset already exists in data/raw. Skipping download.")
        return True
        
    logging.info(f"Downloading {dataset_name} from Kaggle...")
    try:
        import kaggle
    except OSError as e:
        # If Kaggle raises OSError about missing kaggle.json, we can ignore it 
        # if we are setting environment variables, but it's tricky. 
        # Let's just use the Kaggle API.
        pass

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        # authenticate with environment variables
        api.authenticate()
        
        api.dataset_download_files(dataset_name, path=raw_dir, unzip=True)
        logging.info("✅ Dataset downloaded and extracted successfully.")
        return True
    except Exception as e:
        logging.error(f"Failed to download using Kaggle API: {e}")
        logging.info("Falling back to CLI command...")
        ret = os.system(f"kaggle datasets download -d {dataset_name} -p data/raw --unzip")
        if ret == 0:
            logging.info("✅ Dataset downloaded and extracted successfully via CLI.")
            return True
        else:
            logging.error("❌ Failed to download dataset.")
            return False

if __name__ == "__main__":
    download_fer2013()

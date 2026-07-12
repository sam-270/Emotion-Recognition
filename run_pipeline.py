import argparse
import logging
import os
from scripts.download_data import download_fer2013
from src.train import train_model
from src.evaluate import evaluate_model

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main(step):
    if step in ["all", "download"]:
        logging.info("=== STEP 1: Downloading Dataset ===")
        success = download_fer2013()
        if not success:
            logging.error("Failed to download dataset. Exiting.")
            return

    if step in ["all", "train"]:
        logging.info("=== STEP 2: Training Model ===")
        train_model(epochs=2)  # Reduced epochs for rapid demonstration and validation

    if step in ["all", "evaluate"]:
        logging.info("=== STEP 3: Evaluating Model ===")
        evaluate_model()
        
    logging.info("=== Pipeline Completed ===")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Emotion Recognition pipeline.")
    parser.add_argument("--step", choices=["all", "download", "train", "evaluate"], default="all",
                        help="Which step to run. Default is 'all'.")
    args = parser.parse_args()
    main(args.step)

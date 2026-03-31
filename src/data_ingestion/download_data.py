import os
import boto3
from botocore import UNSIGNED
from botocore.client import Config

# Configuration
BUCKET_NAME = 'cse-cic-ids2018'
PREFIX = 'Processed Traffic Data for ML Algorithms/'
REGION = 'ca-central-1'
DOWNLOAD_DIR = 'data/cic-ids2018'

TARGET_FILES = [
    'Friday-02-03-2018_TrafficForML_CICFlowMeter.csv',
    'Friday-16-02-2018_TrafficForML_CICFlowMeter.csv',
    'Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv'
]

def download_data():
    if not os.path.exists(DOWNLOAD_DIR):
        os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    
    print(f"Connecting to S3 Bucket {BUCKET_NAME} anonymously...")
    s3 = boto3.client('s3', region_name=REGION, config=Config(signature_version=UNSIGNED))
    
    for filename in TARGET_FILES:
        object_key = f"{PREFIX}{filename}"
        local_path = os.path.join(DOWNLOAD_DIR, filename)
        
        if os.path.exists(local_path):
            print(f"File {filename} already exists at {local_path}. Skipping.")
            continue
            
        print(f"Downloading {filename}...")
        try:
            # We are using download_file which is efficient for large files and can handle multipart downloading
            s3.download_file(BUCKET_NAME, object_key, local_path)
            print(f"Successfully downloaded {filename}")
        except Exception as e:
            print(f"Failed to download {filename}: {e}")

if __name__ == '__main__':
    download_data()

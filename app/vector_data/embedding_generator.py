import pandas as pd
import numpy as np
import openai
from openai import OpenAI
import os
from pathlib import Path
from tqdm import tqdm
import time
import os

# Set your OpenAI API key (if not set via environment variable)
OPENAI_API_KEY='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'
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
from agents import set_tracing_export_api_key
set_tracing_export_api_key(OPENAI_API_KEY)

# Config
BATCH_SIZE = 100
MODEL = "text-embedding-3-small"

# Create OpenAI client
client = OpenAI()

# File paths
base_dir = Path(__file__).resolve().parent.parent  # points to "app"
input_csv_path = base_dir / "data" / "food_name_cnf.csv"
output_csv_path = base_dir / "vector_data" / "cnf_food_with_embeddings.csv"
output_npy_path = base_dir / "vector_data" / "cnf_embeddings.npy"

# Load CSV and drop rows with missing descriptions
df = pd.read_csv(input_csv_path)
df = df.dropna(subset=["FoodDescription"]).reset_index(drop=True)


# Prepare embeddings
all_embeddings = []

def get_embedding(text):
    response = client.embeddings.create(
        input=text,
        model=MODEL
    )
    return response.data[0].embedding

# Generate embeddings in batches
for i in tqdm(range(0, len(df), BATCH_SIZE), desc="Generating embeddings"):
    batch = df["FoodDescription"].iloc[i:i + BATCH_SIZE].tolist()
    batch_embeddings = [get_embedding(text) for text in batch]
    all_embeddings.extend(batch_embeddings)
    time.sleep(0.5)  # be nice to the API

# Save results
df["embedding"] = all_embeddings
df.to_csv(output_csv_path, index=False)
np.save(output_npy_path, np.array(all_embeddings))

print("Embeddings saved successfully.")
import faiss
import numpy as np
import pandas as pd
import json
import os

# Get current script's directory
base_dir = os.path.dirname(os.path.abspath(__file__))

# Resolve paths
input_csv_path = os.path.join(base_dir, "cnf_food_with_embeddings.csv")
index_output_path = os.path.join(base_dir, "index.faiss")
food_ids_output_path = os.path.join(base_dir, "food_ids.json")

# Load CSV
df = pd.read_csv(input_csv_path)

# Convert embedding column (stringified lists) to actual vectors
embeddings = np.array(df["embedding"].apply(eval).tolist()).astype("float32")

# Create FAISS index
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# Save FAISS index
faiss.write_index(index, index_output_path)

# Save FoodIDs
with open(food_ids_output_path, "w") as f:
    json.dump(df["FoodID"].tolist(), f, indent=2)

print("Index and FoodIDs saved to 'vector_data' folder.")

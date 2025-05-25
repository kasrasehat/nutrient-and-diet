import os
import pandas as pd
import numpy as np
import openai
import faiss

openai.api_key = os.getenv("OPENAI_API_KEY")

def get_embedding(text, model="text-embedding-3-small"):
    response = openai.embeddings.create(input=[text], model=model)
    return np.array(response.data[0].embedding, dtype=np.float32)

def load_index_and_data(source: str):
    base_path = os.path.join(os.path.dirname(__file__), "../vector_data")
    index_path = os.path.join(base_path, f"{source.lower()}_index.faiss")
    data_path = os.path.join(base_path, f"{source.lower()}_embeddings.csv")

    if not os.path.exists(index_path) or not os.path.exists(data_path):
        raise ValueError(f"Nutrient source '{source}' not found.")

    index = faiss.read_index(index_path)
    df = pd.read_csv(data_path)
    return index, df

def match_nutrient_item(description: str, source: str, top_k: int = 1):
    index, df = load_index_and_data(source)
    query_vec = get_embedding(description).reshape(1, -1)
    distances, indices = index.search(query_vec, top_k)

    results = []
    for idx, dist in zip(indices[0], distances[0]):
        results.append({
            "matched_food": df.iloc[idx]["food_description_column"],  # Adjust column name
            "distance": float(dist)
        })
    return results

def match_batch_nutrient_items(descriptions: list[str], source: str, top_k: int = 1):
    index, df = load_index_and_data(source)
    
    # Batch embeddings
    response = openai.embeddings.create(input=descriptions, model="text-embedding-3-small")
    query_vecs = np.array([d.embedding for d in response.data], dtype=np.float32)

    all_results = []
    for desc, vec in zip(descriptions, query_vecs):
        distances, indices = index.search(vec.reshape(1, -1), top_k)
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            results.append({
                "matched_food": df.iloc[idx]["food_description_column"],
                "distance": float(dist)
            })
        all_results.append({
            "input_description": desc,
            "matches": results
        })

    return all_results


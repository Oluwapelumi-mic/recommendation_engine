import os
import json
import hashlib
from openai import OpenAI

client = OpenAI()

CACHE_FILE = "embedding_cache.json"

def generate_embeddings(text: str):
    """
    Generate embeddings for a given text with lightweight caching.
    If an embedding for this text was already generated, reuse it.
    """
    # Normalise text (remove whitespace and lowercase)
    text_clean = text.strip().lower()

    # Create a hash key for this text
    key = hashlib.md5(text_clean.encode("utf-8")).hexdigest()

    # Load cache if available
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            cache = json.load(f)
    else:
        cache = {}

    # Check if embedding exists in cache
    if key in cache:
        return cache[key]

    # If not cached, generate new embedding
    response = client.embeddings.create(
        input=text_clean,
        model="text-embedding-3-large"
    )

    embedding = response.data[0].embedding

    # Save to cache
    cache[key] = embedding
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f)

    return embedding

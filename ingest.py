# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import time
from typing import List
import google.auth
from google.cloud import aiplatform
from google.cloud.aiplatform.matching_engine import MatchingEngineIndex
from app.app_utils.gcs import download_and_extract_text_from_gcs_pdf
import re

# Configuration
_, project_id = google.auth.default()
LOCATION = "us-central1"
BUCKET_NAME = "imaginary-media2"
PDF_BLOB_NAME = "policy/Travel_and_Expense_Policy_Imaginary_Media_Company_FULL.pdf"
INDEX_DISPLAY_NAME = "expense-policy-index"
INDEX_ENDPOINT_DISPLAY_NAME = "expense-policy-index-endpoint"
EMBEDDING_MODEL = "textembedding-gecko@003"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

def get_text_chunks(text: str) -> List[str]:
    """Splits a long text into smaller chunks based on paragraphs."""
    paragraphs = re.split(r'\n\s*\n', text)
    chunks = []
    current_chunk = ""
    for paragraph in paragraphs:
        if len(current_chunk) + len(paragraph) + 1 < CHUNK_SIZE:
            current_chunk += paragraph + "\n\n"
        else:
            chunks.append(current_chunk.strip())
            current_chunk = paragraph + "\n\n"
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks

def get_embeddings(texts: List[str]) -> List[List[float]]:
    """Generates embeddings for a list of texts."""
    aiplatform.init(project=project_id, location=LOCATION)
    model = aiplatform.TextEmbeddingModel.from_pretrained(EMBEDDING_MODEL)
    # The get_embeddings method can take a list of texts
    return [emb.values for emb in model.get_embeddings(texts)]

def create_or_get_index():
    """Creates a new Vertex AI Vector Search index or gets an existing one."""
    aiplatform.init(project=project_id, location=LOCATION)
    indexes = MatchingEngineIndex.list(filter=f'display_name="{INDEX_DISPLAY_NAME}"')
    if indexes:
        print(f"Index '{INDEX_DISPLAY_NAME}' already exists.")
        return indexes[0]

    print(f"Creating index '{INDEX_DISPLAY_NAME}'...")
    return MatchingEngineIndex.create_tree_ah_index(
        display_name=INDEX_DISPLAY_NAME,
        dimensions=768,  # textembedding-gecko models have 768 dimensions
        approximate_neighbors_count=150,
        distance_measure_type="DOT_PRODUCT_DISTANCE",
    )

def main():
    """Main function to run the ingestion pipeline."""
    print("Starting ingestion pipeline...")
    
    # 1. Download and chunk the document
    print("Downloading and chunking the document...")
    text = download_and_extract_text_from_gcs_pdf(BUCKET_NAME, PDF_BLOB_NAME)
    chunks = get_text_chunks(text)
    print(f"Document chunked into {len(chunks)} pieces.")

    # 2. Generate embeddings
    print("Generating embeddings...")
    embeddings = get_embeddings(chunks)
    print(f"{len(embeddings)} embeddings generated.")

    # 3. Create or get the index
    index = create_or_get_index()

    # 4. Upsert embeddings to the index
    print("Upserting embeddings to the index...")
    datapoints = [
        aiplatform.matching_engine.matching_engine_index.IndexDatapoint(
            datapoint_id=str(i),
            feature_vector=embedding
        )
        for i, embedding in enumerate(embeddings)
    ]
    index.upsert_datapoints(datapoints=datapoints)
    print("Embeddings upserted successfully.")

if __name__ == "__main__":
    main()
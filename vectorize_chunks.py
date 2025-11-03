import json
import chromadb
from sentence_transformers import SentenceTransformer
import time
import os

def vectorize_and_index(input_json_file, db_path, collection_name):
    """
    Creates vectors (embeddings) for chunks from a JSON file and saves them
    in a local ChromaDB vector database.
    """
    print("Starting vectorization and indexing process...")

    # === STEP 1: Load prepared chunks ===
    try:
        with open(input_json_file, 'r', encoding='utf-8') as f:
            chunks_data = json.load(f)
        print(f"✅ Successfully loaded {len(chunks_data)} chunks from file '{input_json_file}'.")
    except FileNotFoundError:
        print(f"Error: File '{input_json_file}' not found. Make sure you ran the chunking script.")
        return
    except json.JSONDecodeError:
        print(f"Error: File '{input_json_file}' is corrupted or has invalid JSON format.")
        return

    # === STEP 2: Initialize embedding model ===
    # We use a popular, multilingual model. It's good for starting.
    # In the future, you can replace it with a model specialized for Polish.
    print("Initializing embedding model (this may take a while on first run)...")
    model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
    print("✅ Model ready.")

    # === STEP 3: Configure ChromaDB vector database ===
    # Create a client that will save the database locally in the `db_path` folder
    client = chromadb.PersistentClient(path=db_path)

    # Create (or connect to existing) "collection" - like a table in SQL
    # If the collection already exists, we first delete it to avoid duplicates
    if collection_name in [c.name for c in client.list_collections()]:
        print(f"Collection '{collection_name}' already exists. Deleting it to create a new one.")
        client.delete_collection(name=collection_name)
        
    collection = client.create_collection(name=collection_name)
    print(f"✅ Database and collection '{collection_name}' are ready.")

    # === STEP 4: Vectorization and adding to database ===
    print("Starting vector creation and adding them to the database. This may take several minutes...")
    
    # Prepare data in the format required by ChromaDB
    documents = [chunk['text'] for chunk in chunks_data]
    metadatas = []
    ids = []
    
    # Add more metadata for better search
    for i, chunk in enumerate(chunks_data):
        metadata = {
            'source': chunk['source_file'],
            'chunk_id': chunk['chunk_id'],
            'chunk_size': chunk['chunk_size']
        }
        metadatas.append(metadata)
        ids.append(f"chunk_{i}")

    # Generate embeddings in batches for better performance
    batch_size = 100  # Process 100 chunks at a time
    all_embeddings = []
    
    start_time = time.time()
    for i in range(0, len(documents), batch_size):
        batch_docs = documents[i:i + batch_size]
        print(f"Processing batch {i//batch_size + 1}/{(len(documents) + batch_size - 1)//batch_size}...")
        
        batch_embeddings = model.encode(batch_docs, show_progress_bar=False)
        all_embeddings.extend(batch_embeddings.tolist())
    
    end_time = time.time()
    print(f"✅ Generated {len(all_embeddings)} vectors in {end_time - start_time:.2f} seconds.")

    # Add data to collection in batches for better performance
    print("Adding vectors to database...")
    
    # ChromaDB has a limit on batch size, so we split into smaller parts
    max_batch_size = 5000  # Safe batch size
    total_chunks = len(documents)
    
    for i in range(0, total_chunks, max_batch_size):
        end_idx = min(i + max_batch_size, total_chunks)
        batch_docs = documents[i:end_idx]
        batch_embeddings = all_embeddings[i:end_idx]
        batch_metadatas = metadatas[i:end_idx]
        batch_ids = ids[i:end_idx]
        
        print(f"Adding batch {i//max_batch_size + 1}/{(total_chunks + max_batch_size - 1)//max_batch_size} ({len(batch_docs)} chunks)...")
        
        collection.add(
            embeddings=batch_embeddings,
            documents=batch_docs,
            metadatas=batch_metadatas,
            ids=batch_ids
        )

    print("\n--- Finished ---")
    print(f"✅ Successfully added {collection.count()} documents to the vector database.")
    print(f"Your knowledge base is ready and located in folder: '{db_path}'")
    
    # Additional statistics
    print(f"\n📊 Database statistics:")
    print(f"   - Number of documents: {collection.count()}")
    print(f"   - Database size: {sum(chunk['chunk_size'] for chunk in chunks_data):,} characters")
    print(f"   - Average chunk size: {sum(chunk['chunk_size'] for chunk in chunks_data) / len(chunks_data):.0f} characters")


if __name__ == '__main__':
    INPUT_JSON_FILE = 'chunks.json' # Input file with chunks
    DB_DIRECTORY = 'chroma_db'      # Name of folder where database will be saved
    COLLECTION_NAME = 'financial_docs_pl' # Name of "table" in database

    vectorize_and_index(INPUT_JSON_FILE, DB_DIRECTORY, COLLECTION_NAME)

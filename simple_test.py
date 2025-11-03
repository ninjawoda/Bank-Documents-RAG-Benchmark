#!/usr/bin/env python3
"""
Simple test of local model on vector database
"""

import json
import chromadb
from sentence_transformers import SentenceTransformer
import requests
import time

def test_rag_system():
    """Test RAG system."""
    print("🏦 Testing local model on banking documents")
    print("=" * 60)
    
    # Check LM Studio
    try:
        response = requests.get("http://localhost:1234/v1/models", timeout=5)
        print("✅ LM Studio is available")
    except requests.exceptions.RequestException:
        print("❌ Cannot connect to LM Studio")
        return
    
    # Initialize system
    print("Initializing RAG system...")
    client = chromadb.PersistentClient(path="chroma_db")
    collection = client.get_collection(name="financial_docs_pl")
    embedding_model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
    
    print(f"✅ RAG system ready! Database contains {collection.count()} documents.")
    
    # Test question
    question = "Jakie są opłaty za konto w mBanku?"
    print(f"\n🤔 Question: {question}")
    print("=" * 60)
    
    # Search for similar documents
    print("🔍 Searching for similar documents...")
    query_embedding = embedding_model.encode([question])
    
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=3,
        include=['documents', 'metadatas', 'distances']
    )
    
    print(f"📚 Found {len(results['documents'][0])} similar documents:")
    for i, (doc, meta, dist) in enumerate(zip(results['documents'][0], results['metadatas'][0], results['distances'][0])):
        print(f"  {i+1}. {meta['source']} (similarity: {1-dist:.3f})")
        print(f"     {doc[:150]}...")
    
    # Prepare context
    context_docs = results['documents'][0]
    context_metadata = results['metadatas'][0]
    
    context = "\n\n".join([
        f"Dokument {i+1} ({meta['source']}):\n{doc}"
        for i, (doc, meta) in enumerate(zip(context_docs, context_metadata))
    ])
    
    # Prepare prompt
    system_prompt = """Jesteś ekspertem bankowym. Odpowiadaj na pytania na podstawie podanych dokumentów bankowych. 
Odpowiadaj w języku polskim, konkretnie i profesjonalnie. Jeśli nie znajdziesz odpowiedzi w dokumentach, powiedz to jasno."""
    
    user_prompt = f"""Na podstawie poniższych dokumentów bankowych, odpowiedz na pytanie: {question}

DOKUMENTY:
{context}

ODPOWIEDŹ:"""
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    # Call model
    print(f"\n🤖 Calling Bielik-11b model...")
    print(f"📝 Context length: {len(context)} characters")
    start_time = time.time()
    
    payload = {
        "model": "bielik-11b-v2.6-instruct",
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 2000,
        "stream": False
    }
    
    try:
        response = requests.post("http://localhost:1234/v1/chat/completions", json=payload, timeout=120)
        response.raise_for_status()
        result = response.json()
        
        answer = result['choices'][0]['message']['content']
        end_time = time.time()
        
        print(f"✅ Answer received in {end_time - start_time:.2f} seconds")
        print(f"\n💬 Model answer:")
        print("-" * 60)
        print(answer)
        print("-" * 60)
        
    except requests.exceptions.RequestException as e:
        print(f"❌ Connection error with model: {e}")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_rag_system()

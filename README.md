
🏦 Bank Documents RAG System
A Retrieval-Augmented Generation (RAG) system for searching and answering questions about Polish banking documents.

🧠 Project Origin & Goals
This project was initiated as a hands-on, collaborative effort to explore practical AI engineering concepts — particularly RAG pipelines, vector databases, and LLM integration.
The main goal was not only to build a functional RAG system, but also to create a practical learning environment for mentoring and knowledge sharing with peers new to the AI/ML space.It started as an internal initiative to understand how LLMs can be applied to structured document retrieval in real-world scenarios.

🚀 Features
* Intelligent document chunking using LangChain
* Vectorization with SentenceTransformers (multilingual model)
* Vector database powered by ChromaDB
* Local model testing (via LM Studio + Bielik-11b)

📋 Requirements
* Python 3.8+
* LM Studio (for local LLM inference)

🛠️ Installation
# 1. Clone the repository
git clone <repo-url>
cd bank-documents-rag

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# 3. Install dependencies
pip install -r requirements.txt

📚 Usage
1. Prepare documents
Place your .txt files inside the documents/ directory.
2. Chunk documents
python langchain_chunking.py
3. Vectorize chunks
python vectorize_chunks.py
4. Run a test query
# Make sure LM Studio is running with the Bielik-11b model
python simple_test.py

⚙️ Configuration
Chunking (langchain_chunking.py)
INPUT_TEXT_DIR = 'documents'      # Folder with source documents
OUTPUT_JSON_FILE = 'chunks.json'  # Output file for chunked text
CHUNK_SIZE = 1000                 # Chunk size
CHUNK_OVERLAP = 200               # Overlap between chunks
Vectorization (vectorize_chunks.py)
INPUT_JSON_FILE = 'chunks.json'           # Chunk file
DB_DIRECTORY = 'chroma_db'                # Vector database directory
COLLECTION_NAME = 'financial_docs_pl'     # Collection name
Test (simple_test.py)
# Automatically connects to the ChromaDB database
# Requires LM Studio running on localhost:1234

🎯 Example Usage
# The system automatically:
# 1. Finds similar document chunks
# 2. Builds the context
# 3. Sends the prompt to the model
# 4. Returns the answer

Question: "What are the account fees in mBank?"
Answer: [Detailed response based on retrieved documents]

📊 Stats
* 38,014 document chunks
* 531 MB vector database
* ~60 seconds average response time
* Model: Bielik-11b-v2.6-instruct

🔮 Future Work
* Turn this system into a benchmark for testing local LLMs on information retrieval tasks in Polish.
* Add evaluation metrics for answer accuracy, retrieval quality, and response latency.
* Develop a web interface for interactive testing and visualization of results.
* Extend dataset coverage beyond banking — e.g. legal or government documents.

🔧 Troubleshooting
LM Studio not responding
* Make sure the server is running on localhost:1234
* Verify that the model is loaded
* Increase the timeout value in simple_test.py
Memory errors
* Reduce CHUNK_SIZE during chunking
* Use a smaller model
* Increase available RAM
Poor answer quality
* Increase n_results in the retrieval step
* Improve source document quality
* Adjust the prompt in simple_test.py

📄 License
MIT License


import os
import json
from langchain.text_splitter import RecursiveCharacterTextSplitter

def chunk_all_files(input_dir, output_file, chunk_size, chunk_overlap):
    """
    Splits all text files from the input directory into chunks
    and saves the result in a single JSON file.
    """
    all_chunks = []
    
    if not os.path.exists(input_dir):
        print(f"Error: Input directory '{input_dir}' does not exist.")
        return

    # Initialize "intelligent" splitter from LangChain
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""], # Separator hierarchy
    )

    file_counter = 0
    total_chunks = 0
    
    for filename in os.listdir(input_dir):
        if filename.lower().endswith('.txt'):
            file_path = os.path.join(input_dir, filename)
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                
                if not text.strip():
                    print(f"File '{filename}' is empty. Skipping.")
                    continue

                # Split text into chunks
                chunks = text_splitter.split_text(text)
                
                # Add chunks to list with metadata
                for i, chunk_text in enumerate(chunks):
                    chunk_metadata = {
                        'source_file': filename,
                        'chunk_id': i,
                        'text': chunk_text,
                        'chunk_size': len(chunk_text)  # Added: chunk size
                    }
                    all_chunks.append(chunk_metadata)
                
                file_counter += 1
                total_chunks += len(chunks)
                print(f"Processed file: {filename} -> {len(chunks)} chunks.")

            except Exception as e:
                print(f"Error processing file {filename}: {e}")

    # Save all chunks to a single JSON file
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_chunks, f, ensure_ascii=False, indent=4)
        
        print(f"\n✅ Finished! Processed {file_counter} files.")
        print(f"Created {total_chunks} chunks in total.")
        print(f"Result saved to file: '{output_file}'")
        
        # Additional statistics
        if all_chunks:
            avg_chunk_size = sum(chunk['chunk_size'] for chunk in all_chunks) / len(all_chunks)
            print(f"Average chunk size: {avg_chunk_size:.0f} characters")
            print(f"Largest chunk size: {max(chunk['chunk_size'] for chunk in all_chunks)} characters")
            print(f"Smallest chunk size: {min(chunk['chunk_size'] for chunk in all_chunks)} characters")

    except Exception as e:
        print(f"Error saving to JSON file: {e}")


if __name__ == '__main__':
    # === SETTINGS ===
    INPUT_TEXT_DIR = 'cleaned_texts'  # Fixed: 'cleaned_text' -> 'cleaned_texts'
    OUTPUT_JSON_FILE = 'chunks.json' # Output file name

    # Chunking parameters - you can experiment with these!
    # Chunk_size: target size of each chunk in characters.
    # Chunk_overlap: number of characters of overlap between consecutive chunks.
    CHUNK_SIZE = 1000  # Good starting point
    CHUNK_OVERLAP = 200 # Ensures context preservation at chunk boundaries

    chunk_all_files(INPUT_TEXT_DIR, OUTPUT_JSON_FILE, CHUNK_SIZE, CHUNK_OVERLAP)

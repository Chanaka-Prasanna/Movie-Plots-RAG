import os
import json
import pandas as pd
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import faiss

# Load environment variables
load_dotenv()

# --- Configuration ---
# Using a standard Gemini model. 
# Ensure GOOGLE_API_KEY is set in your .env file.
MODEL_NAME = "google_genai:gemini-3-pro-preview" 
EMBEDDING_MODEL = "models/embedding-001"
DATASET_PATH = "./wiki_movie_plots_deduped.csv"
SUBSET_SIZE = 500  # Number of rows to load
CHUNK_SIZE = 1500  # Approx 300 words
CHUNK_OVERLAP = 150
TOP_K = 3

def main():
    print("Initializing RAG system...")

    # 1. Setup Models
    try:
        llm = init_chat_model(MODEL_NAME)
        embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    except Exception as e:
        print(f"Error initializing models: {e}")
        print("Please ensure GOOGLE_API_KEY is set in your .env file.")
        return

    # 2. Load & Preprocess Data (Subset)
    print(f"Loading top {SUBSET_SIZE} rows from dataset...")
    try:
        df = pd.read_csv(DATASET_PATH, nrows=SUBSET_SIZE)
    except FileNotFoundError:
        print(f"Error: File {DATASET_PATH} not found.")
        return

    documents = []
    for _, row in df.iterrows():
        title = row.get('Title', 'Unknown Title')
        plot = row.get('Plot', '')
        if pd.isna(plot) or plot == "":
            continue
        # Create document with metadata
        documents.append(Document(page_content=plot, metadata={"title": title}))

    print(f"Loaded {len(documents)} documents.")

    # 3. Chunking
    print("Chunking documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunked_docs = text_splitter.split_documents(documents)
    print(f"Created {len(chunked_docs)} chunks.")

    # 4. Embed & Store
    print("Embedding and storing in FAISS...")
    # Calculate embedding dimension dynamically
    try:
        sample_embedding = embeddings.embed_query("test")
        embedding_dim = len(sample_embedding)
    except Exception as e:
        print(f"Error generating embeddings: {e}")
        return

    index = faiss.IndexFlatL2(embedding_dim)
    vector_store = FAISS(
        embedding_function=embeddings,
        index=index,
        docstore=InMemoryDocstore(),
        index_to_docstore_id={},
    )
    
    vector_store.add_documents(chunked_docs)
    print("Vector store ready.")

    # 5. Retrieval & Generation Logic
    def query_rag(query_text):
        print(f"\nQuerying: {query_text}")
        
        # Retrieve
        retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})
        retrieved_docs = retriever.invoke(query_text)
        
        # Format context
        context_list = []
        for doc in retrieved_docs:
            context_list.append(f"Title: {doc.metadata['title']}\nPlot Snippet: {doc.page_content}")
        
        context_str = "\n\n".join(context_list)
        
        # Generate Answer
        system_prompt = """You are a helpful movie expert assistant. 
Use the provided context to answer the user's question.
If the answer is not in the context, say you don't know based on the available data.

Output strictly valid JSON with the following keys:
- "answer": The natural language answer.
- "contexts": A list of the specific plot snippets used to answer.
- "reasoning": A brief explanation of how you derived the answer from the context.
"""
        
        user_prompt = f"""Context:
{context_str}

Question: 
{query_text}
"""
        
        messages = [
            ("system", system_prompt),
            ("human", user_prompt),
        ]
        
        response = llm.invoke(messages)
        
        # Parse JSON
        try:
            content = response.content
            if isinstance(content, list):
                # Handle list content (e.g. from some Gemini versions)
                text_parts = []
                for part in content:
                    if isinstance(part, str):
                        text_parts.append(part)
                    elif isinstance(part, dict) and 'text' in part:
                        text_parts.append(part['text'])
                content = "".join(text_parts)
            
            content = content.strip()
            # Clean up markdown code blocks if present
            if content.startswith("```json"):
                content = content[7:]
            if content.endswith("```"):
                content = content[:-3]
            
            result_json = json.loads(content.strip())
            return result_json
        except json.JSONDecodeError:
            # Fallback if JSON parsing fails
            return {
                "answer": response.content,
                "contexts": [d.page_content[:100] + "..." for d in retrieved_docs],
                "reasoning": "Could not parse structured JSON response."
            }

    # Interactive Loop or Example
    while True:
        user_input = input("\nEnter a movie question (or 'quit' to exit): ")
        if user_input.lower() in ['quit', 'exit']:
            break
        
        result = query_rag(user_input)
        print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()

# Movie Plot RAG System

A lightweight Retrieval-Augmented Generation (RAG) system that answers questions about movie plots using a subset of the Wikipedia Movie Plots dataset. This project demonstrates a minimal pipeline connecting data loading, chunking, embedding (FAISS), retrieval, and LLM generation (Gemini).

## Prerequisites

- Python 3.8+
- A Google Cloud API Key (for Gemini models)

## Setup Instructions

Follow these steps to set up and run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/Chanaka-Prasanna/Movie-Plots-RAG.git
cd "Movie-Plots-RAG"
```

### 2. Create and Activate a Virtual Environment

It is recommended to use a virtual environment to manage dependencies.

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate
```

**macOS/Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the root directory and add your Google API Key:

```env
GOOGLE_API_KEY=your_actual_api_key_here
```

Read this article for help: https://ai.google.dev/gemini-api/docs/api-key#import-projects

### 5. Run the Application

```bash
python rag.py
```

The system will initialize, load the dataset, build the vector index, and then enter an interactive mode.

**Using the Interactive Terminal:**

- The application will continuously prompt you to enter movie-related questions
- You can ask as many questions as you want in a single session
- Type `quit` to end the session and close the application
- Each query returns a structured JSON response with the answer, contexts used, and reasoning

## Sample Questions & Edge Cases

Since this system is trained on a small subset of early cinema (approx. 1901–1910), try these questions to test its capabilities and limitations:

**1. Specific Plot Details:**

- "How do the bandits escape in _The Great Train Robbery_?"
- "What happens to the bartender in _Kansas Saloon Smashers_?"

**2. Thematic/Generic Search:**

- "Are there any movies about a trip to the moon?" (Tests semantic understanding of _Love by the Light of the Moon_ or similar titles)
- "Tell me about a movie involving a beanstalk."

**3. Edge Cases:**

- **Out of Scope:** "What happens in the movie _The Matrix_?"
  - _Expected Behavior:_ The system should state it doesn't know based on the available context.
- **Metadata vs. Plot:** "Who directed _The Great Train Robbery_?"
  - _Expected Behavior:_ Since the system only indexes the **Plot** text (and Title as metadata), it might not know the director unless it's explicitly mentioned in the plot description.
- **Short/Abstract Plots:** "Describe the movie _The Martyred Presidents_."
  - _Expected Behavior:_ Should retrieve the very short, descriptive plot about the two-shot film.

## Configuration & Testing

You can modify the following parameters in `rag.py` to experiment with different settings:

### Configurable Parameters (Lines 18-24)

```python
MODEL_NAME = "google_genai:gemini-3-pro-preview"  # LLM model to use
EMBEDDING_MODEL = "models/embedding-001"           # Embedding model
DATASET_PATH = "./wiki_movie_plots_deduped.csv"    # Path to dataset
SUBSET_SIZE = 500                                  # Number of movies to load
CHUNK_SIZE = 1500                                  # Characters per chunk (~300 words)
CHUNK_OVERLAP = 150                                # Overlap between chunks
TOP_K = 3                                          # Number of chunks to retrieve
```

### Recommended Testing Configurations

**1. Small Dataset (Fast Testing):**

- `SUBSET_SIZE = 100`
- `TOP_K = 2`

**2. Larger Context Window:**

- `CHUNK_SIZE = 2000`
- `CHUNK_OVERLAP = 200`
- `TOP_K = 5`

**3. More Precise Retrieval:**

- `SUBSET_SIZE = 200`
- `TOP_K = 1` (only the best match)

## Project Structure

- `rag.py`: Main application script containing the RAG pipeline.
- `wiki_movie_plots_deduped.csv`: Dataset source.
- `requirements.txt`: Python dependencies.

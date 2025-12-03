# Exobrain - RAG Implementation

Let's build an exobrain assistant that can remember all the things using current RAG best practices. There are sample HTML files in `/app/docs` containing legislation around AI.

- https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:52021PC0206
- https://legistar.council.nyc.gov/LegislationDetail.aspx?ID=4344524&GUID=B051915D-A9AC-451E-81F8-6596032FA3F9

## Setup

**Fork this repo to your user account**

```bash
git clone git@github.com:[your-username]/exobrain.git
cd exobrain
git remote add upstream git@github.com:aice-course/exobrain.git
```

### Environment

You'll need an API key for [Langfuse](https://langfuse.com/) as well as Google AI. There are also some internal environment variables for connecting the app container to the db.

```bash
cp sample.env .env
```

### Docker Setup

The docker container is built off the pytorch container (3.5GB download) and should take a minute or two to install once that is downloaded.

#### Ubuntu/Mac
```bash
sudo service docker start  # Ubuntu only
./build-docker
./start-docker  # Opens shell in container
./stop-docker   # When done
```

#### Windows (PowerShell)
```powershell
New-Item -ItemType Directory -Force -Path .\pgdata
docker-compose build
docker-compose up -d
docker-compose exec app /bin/bash
docker-compose down  # When done
```

### Running without Docker

Install postgres locally and adjust env vars. Then:

```bash
uv venv
uv sync
```

### Setting up Langfuse

1. Visit https://cloud.langfuse.com and create an account
2. Create a new project in the Langfuse dashboard
3. Create a new API key
4. Paste the secret and public keys into your .env file
5. Restart your servers

## Running

From the app container shell:

```bash
uv run main.py [commands]
```

Use `./psql` to inspect the postgres database directly.

## Learning Path

### Step 0: Review Code & Current State

Run `python main.py` and ask questions about the EU AI Act. See what the base LLM knows without RAG.

Have a look through the [demo code](./app/demo.py) - it demonstrates RAG practices including:
- chunking parameters (1000 chars, 200 overlap)
- Rich metadata for better retrieval
- MMR (Max Marginal Relevance) for diverse results
- Multi-query retrieval for better coverage
- Langfuse integration for observability

### Step 1: Document Chunking

Transform documents into chunks

```python
chunk_size=1000      
chunk_overlap=200    
```

**Why?** Better embedding models can capture meaning in smaller chunks, and more overlap prevents context loss at boundaries.

Resources:
- https://python.langchain.com/docs/concepts/text_splitters/
- https://python.langchain.com/docs/integrations/text_embedding/bge_huggingface/

### Step 2: Setup PGVector with Rich Metadata

Create your vector store with proper configuration:

```python
# Add metadata to each chunk
metadata = {
    "source": filename,
    "chunk_index": i,
    "document_type": "legal",
    "language": "en",
    "indexed_at": datetime.now()
}
```

Resources:
- https://python.langchain.com/docs/integrations/vectorstores/pgvector/
- https://python.langchain.com/docs/how_to/indexing/

### Step 3: Advanced Retrieval with MMR

Don't just retrieve similar chunks - ensure diversity:

```python
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)
```

**Why?** MMR prevents getting 4 chunks that all say the same thing.

### Step 4: Build Production RAG Chain

Implement streaming and proper error handling:

```python
template = """Answer based only on the following context.
If you cannot answer, say "I don't have enough information."

Context: {context}
Question: {question}
Answer:"""
```

Resources:
- https://python.langchain.com/docs/tutorials/rag/
- https://python.langchain.com/docs/how_to/streaming/

### Step 5: Observability with Langfuse

Track every step of your RAG pipeline:
- Which documents were retrieved
- Token usage and costs
- Response quality

https://langfuse.com/docs/integrations/langchain/tracing

## Stretch Goals

### Level 1: Additional Features
- Add PDF and website loaders
- Implement metadata filtering (e.g., "only from EU documents")
- Add caching for repeated queries

### Level 2: Advanced Retrieval
- Implement ensemble retrieval (BM25 + vector search)
- Try multi-query retrieval for better coverage (see demo.py for example)
- Add query analysis to extract filters

### Level 3: Production Optimizations
- Convert to async operations
- Implement batch embedding processing
- Add Redis caching layer
- Create evaluation metrics

### Level 4: Cutting Edge
- Implement HyDE (Hypothetical Document Embeddings)
- Try self-querying retriever
- Experiment with LangGraph architecture

## Evaluation Tips

When comparing approaches, measure:
- **Retrieval quality**: Are the right chunks found?
- **Answer quality**: Is the response accurate and complete?
- **Performance**: How fast is retrieval?
- **Cost**: How many tokens/API calls?

Create a test set of questions with known good answers to systematically evaluate improvements.

## Resources

- [Current LangChain RAG docs](https://python.langchain.com/docs/tutorials/rag/)
- [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard) for embedding models
- [Chat LangChain](https://chat.langchain.com/) for documentation questions

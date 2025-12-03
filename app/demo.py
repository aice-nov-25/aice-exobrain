# Updated demo.py following current RAG best practices
from dotenv import load_dotenv
load_dotenv()

import os
from datetime import datetime
from langchain_community.document_loaders import BSHTMLLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema.runnable import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.indexes import SQLRecordManager, index
from transformers import AutoTokenizer
from langfuse.callback import CallbackHandler

# 1. Load document
FILENAME = 'docs/eu-ai-act.html'
loader = BSHTMLLoader(FILENAME)

# 2. Modern chunking with updated parameters
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # Updated from 1500
    chunk_overlap=200,  # Updated from 20
    length_function=lambda text: len(tokenizer.tokenize(text, truncation=True)),
    is_separator_regex=False,
)
chunks = loader.load_and_split(text_splitter)

# 3. Add rich metadata
for i, chunk in enumerate(chunks):
    chunk.metadata.update({
        "source": FILENAME,
        "chunk_index": i,
        "total_chunks": len(chunks),
        "indexed_at": datetime.now().isoformat(),
        "document_type": "legal",
        "language": "en"
    })

print(f"Created {len(chunks)} chunks with rich metadata")

# 4. Configure embeddings
EMBEDDING_MODEL_KWARGS = {'device': 'cpu'}
EMBEDDING_ENCODE_KWARGS = {'normalize_embeddings': True}

embedding_function = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME,
    model_kwargs=EMBEDDING_MODEL_KWARGS,
    encode_kwargs=EMBEDDING_ENCODE_KWARGS,
)

# 5. Setup vector store with distance metric
TABLE_NAME = "exobrain"
CONNECTION_STRING = PGVector.connection_string_from_db_params(
    driver="psycopg",
    user=os.getenv('POSTGRES_USER', 'postgres'),
    password=os.getenv('POSTGRES_PASSWORD', 'password'),
    host=os.getenv('POSTGRES_HOST', 'db'),
    port=5432,
    database=os.getenv('POSTGRES_DB', 'postgres'),
)

vectorstore = PGVector(
    embeddings=embedding_function,
    collection_name=TABLE_NAME,
    connection=CONNECTION_STRING,
    use_jsonb=True,
    # Note: PGVector uses cosine similarity by default
)

# 6. Setup index management
namespace = "pgvector/exobrain"
RECORD_MANAGER_URL = f"postgresql+psycopg://{os.getenv('POSTGRES_USER', 'postgres')}:{os.getenv('POSTGRES_PASSWORD', 'password')}@{os.getenv('POSTGRES_HOST', 'db')}:5432/{os.getenv('POSTGRES_DB', 'postgres')}"

record_manager = SQLRecordManager(namespace, db_url=RECORD_MANAGER_URL)
record_manager.create_schema()

# Index documents
result = index(
    chunks,
    record_manager,
    vectorstore,
    cleanup="incremental",
    source_id_key="source",
)
print(f"Indexing result: {result}")

# 7. Create advanced retriever with MMR
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5  # Balance between relevance and diversity
    }
)

# 8. Setup Langfuse observability
langfuse_handler = CallbackHandler(
    os.getenv('LANGFUSE_PUBLIC_KEY'),
    os.getenv('LANGFUSE_SECRET_KEY'),
    os.getenv('LANGFUSE_HOST'),
)

# 9. Create RAG chain with streaming
model = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash-exp",  # Updated model
    temperature=0,
    callbacks=[langfuse_handler]
)

template = """Answer the question based only on the following context. 
If you cannot answer based on the context, say "I don't have enough information to answer this question."

Context: {context}

Question: {question}

Answer:"""

prompt = ChatPromptTemplate.from_template(template)

# Build streaming RAG chain
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt 
    | model 
    | StrOutputParser()
)

# 10. Test with streaming and observability
print("\n--- MMR RAG ---\n")
query = "what are the penalties for breaching the EU AI ACT"

for chunk in rag_chain.stream(query, {"callbacks": [langfuse_handler]}):
    print(chunk, end="", flush=True)

print("\n\n--- Advanced: Multi-query example ---\n")

# 11. Bonus: Multi-query retrieval (if you want to get fancy)
from langchain.retrievers.multi_query import MultiQueryRetriever

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=retriever,
    llm=model
)

# Test multi-query
advanced_chain = (
    {"context": multi_query_retriever, "question": RunnablePassthrough()}
    | prompt 
    | model 
    | StrOutputParser()
)

query2 = "How does the EU regulate artificial intelligence systems?"
for chunk in advanced_chain.stream(query2, {"callbacks": [langfuse_handler]}):
    print(chunk, end="", flush=True)

print("\n")

import os
import tempfile
import requests
from datetime import datetime
from langchain_community.document_loaders import BSHTMLLoader, WebBaseLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.indexes import SQLRecordManager, index
from transformers import AutoTokenizer
from urllib.parse import urlparse

def save_html(filepath):
    """Save an HTML file to the vector store with modern RAG best practices"""
    print(f"Loading HTML file: {filepath}")
    
    # Step 1: Load the document
    loader = BSHTMLLoader(filepath)
    documents = loader.load()
    
    if not documents:
        print(f"Error: No content found in {filepath}")
        return
    
    print(f"Loaded {len(documents)} document(s)")
    
    # Step 2: Setup text splitter with modern parameters
    EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,  # Modern best practice
        chunk_overlap=200,  # Significant overlap for context
        length_function=lambda text: len(tokenizer.tokenize(text, truncation=True)),
        is_separator_regex=False,
    )
    
    chunks = text_splitter.split_documents(documents)
    
    # Step 3: Add rich metadata to each chunk
    for i, chunk in enumerate(chunks):
        chunk.metadata.update({
            "source": filepath,
            "chunk_index": i,
            "total_chunks": len(chunks),
            "indexed_at": datetime.now().isoformat(),
            "document_type": "legal" if "act" in filepath.lower() or "law" in filepath.lower() else "general",
            "language": "en",
            "filename": os.path.basename(filepath)
        })
    
    print(f"Created {len(chunks)} chunks with rich metadata")
    
    # Step 4: Setup embeddings
    EMBEDDING_MODEL_KWARGS = {'device': 'cpu'}
    EMBEDDING_ENCODE_KWARGS = {'normalize_embeddings': True}
    
    embedding_function = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs=EMBEDDING_MODEL_KWARGS,
        encode_kwargs=EMBEDDING_ENCODE_KWARGS,
    )
    
    # Step 5: Setup PGVector connection
    CONNECTION_STRING = PGVector.connection_string_from_db_params(
        driver="psycopg",
        user=os.getenv('POSTGRES_USER', 'exobrainuser'),
        password=os.getenv('POSTGRES_PASSWORD', 'exobrainpass'),
        host=os.getenv('POSTGRES_HOST', 'db'),
        port=5432,
        database=os.getenv('POSTGRES_DB', 'exobraindb'),
    )
    
    # Create vector store
    vectorstore = PGVector(
        embeddings=embedding_function,
        collection_name="exobrain",
        connection=CONNECTION_STRING,
        use_jsonb=True,
    )
    
    # Step 6: Setup index management to prevent duplicates
    namespace = "pgvector/exobrain"
    RECORD_MANAGER_URL = f"postgresql+psycopg://{os.getenv('POSTGRES_USER', 'exobrainuser')}:{os.getenv('POSTGRES_PASSWORD', 'exobrainpass')}@{os.getenv('POSTGRES_HOST', 'db')}:5432/{os.getenv('POSTGRES_DB', 'exobraindb')}"
    
    record_manager = SQLRecordManager(namespace, db_url=RECORD_MANAGER_URL)
    record_manager.create_schema()
    
    # Step 7: Index documents with deduplication
    print("Indexing documents...")
    result = index(
        chunks,
        record_manager,
        vectorstore,
        cleanup="incremental",  # Remove outdated chunks
        source_id_key="source",
    )
    
    print(f"Indexing complete: {result}")
    print(f"Successfully saved {filepath} to the vector store!")

def save_url(url):
    """Save a URL to the vector store with modern RAG best practices"""
    print(f"Loading URL: {url}")
    
    try:
        # Step 1: Load the document from URL
        loader = WebBaseLoader(url)
        documents = loader.load()
        
        if not documents:
            print(f"Error: No content found at {url}")
            return
        
        print(f"Loaded {len(documents)} document(s)")
        
        # Step 2: Setup text splitter with modern parameters
        EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
        tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,  # Modern best practice
            chunk_overlap=200,  # Significant overlap for context
            length_function=lambda text: len(tokenizer.tokenize(text, truncation=True)),
            is_separator_regex=False,
        )
        
        chunks = text_splitter.split_documents(documents)
        
        # Step 3: Add rich metadata to each chunk
        parsed_url = urlparse(url)
        domain = parsed_url.netloc
        
        for i, chunk in enumerate(chunks):
            chunk.metadata.update({
                "source": url,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "indexed_at": datetime.now().isoformat(),
                "document_type": "web_page",
                "language": "en",
                "domain": domain,
                "url": url
            })
        
        print(f"Created {len(chunks)} chunks with rich metadata")
        
        # Step 4: Setup embeddings
        EMBEDDING_MODEL_KWARGS = {'device': 'cpu'}
        EMBEDDING_ENCODE_KWARGS = {'normalize_embeddings': True}
        
        embedding_function = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs=EMBEDDING_MODEL_KWARGS,
            encode_kwargs=EMBEDDING_ENCODE_KWARGS,
        )
        
        # Step 5: Setup PGVector connection
        CONNECTION_STRING = PGVector.connection_string_from_db_params(
            driver="psycopg",
            user=os.getenv('POSTGRES_USER', 'exobrainuser'),
            password=os.getenv('POSTGRES_PASSWORD', 'exobrainpass'),
            host=os.getenv('POSTGRES_HOST', 'db'),
            port=5432,
            database=os.getenv('POSTGRES_DB', 'exobraindb'),
        )
        
        # Create vector store
        vectorstore = PGVector(
            embeddings=embedding_function,
            collection_name="exobrain",
            connection=CONNECTION_STRING,
            use_jsonb=True,
        )
        
        # Step 6: Setup index management to prevent duplicates
        namespace = "pgvector/exobrain"
        RECORD_MANAGER_URL = f"postgresql+psycopg://{os.getenv('POSTGRES_USER', 'exobrainuser')}:{os.getenv('POSTGRES_PASSWORD', 'exobrainpass')}@{os.getenv('POSTGRES_HOST', 'db')}:5432/{os.getenv('POSTGRES_DB', 'exobraindb')}"
        
        record_manager = SQLRecordManager(namespace, db_url=RECORD_MANAGER_URL)
        record_manager.create_schema()
        
        # Step 7: Index documents with deduplication
        print("Indexing documents...")
        result = index(
            chunks,
            record_manager,
            vectorstore,
            cleanup="incremental",  # Remove outdated chunks
            source_id_key="source",
        )
        
        print(f"Indexing complete: {result}")
        print(f"Successfully saved {url} to the vector store!")
        
    except Exception as e:
        print(f"Error saving URL {url}: {str(e)}")
        return
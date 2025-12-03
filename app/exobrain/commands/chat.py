import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_postgres import PGVector
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema.runnable import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langfuse.callback import CallbackHandler

# Initialize Langfuse handler (it will use env vars automatically)
handler = CallbackHandler()

# Initialize model with updated version
model = ChatGoogleGenerativeAI(
    callbacks=[handler], 
    model="gemini-2.0-flash-exp",
    temperature=0
)

def get_vectorstore():
    """Get the vector store for RAG"""
    # Setup embeddings (same as in save.py)
    EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
    EMBEDDING_MODEL_KWARGS = {'device': 'cpu'}
    EMBEDDING_ENCODE_KWARGS = {'normalize_embeddings': True}
    
    embedding_function = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs=EMBEDDING_MODEL_KWARGS,
        encode_kwargs=EMBEDDING_ENCODE_KWARGS,
    )
    
    # Setup PGVector connection
    CONNECTION_STRING = PGVector.connection_string_from_db_params(
        driver="psycopg",
        user=os.getenv('POSTGRES_USER', 'exobrainuser'),
        password=os.getenv('POSTGRES_PASSWORD', 'exobrainpass'),
        host=os.getenv('POSTGRES_HOST', 'db'),
        port=5432,
        database=os.getenv('POSTGRES_DB', 'exobraindb'),
    )
    
    # Return vector store
    return PGVector(
        embeddings=embedding_function,
        collection_name="exobrain",
        connection=CONNECTION_STRING,
        use_jsonb=True,
    )

def chat():
    """Enhanced chat with RAG capabilities"""
    
    # Try to get vector store for RAG
    try:
        vectorstore = get_vectorstore()
        
        # Create MMR retriever for diverse results
        retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 4,  # Return 4 documents
                "fetch_k": 10,  # Fetch 10 before MMR filtering
                "lambda_mult": 0.5  # Balance relevance vs diversity
            }
        )
        
        # RAG prompt template
        template = """You are a helpful assistant with access to documents about AI legislation.

Use the following context to answer the question. If you cannot answer based on the context, say "I don't have enough information in my documents to answer this question."

Context: {context}

Question: {input}

Answer:"""
        
        prompt = ChatPromptTemplate.from_template(template)
        
        # Build RAG chain with streaming
        rag_chain = (
            {"context": retriever, "input": RunnablePassthrough()}
            | prompt
            | model
            | StrOutputParser()
        )
        
        print("🧠 Exobrain RAG mode activated! I have access to your saved documents.")
        print("💡 Try asking about the EU AI Act or NYC employment laws!")
        
    except Exception as e:
        print(f"⚠️  Could not connect to vector store: {e}")
        print("📝 Running in basic chat mode. Use 'save' command to add documents.")
        
        # Fallback to basic chat
        template = "You are a helpful assistant. {input}"
        prompt = ChatPromptTemplate.from_template(template)
        rag_chain = prompt | model | StrOutputParser()
    
    print("\nType 'exit' or '/exit' to quit.\n")
    
    try:
        while True:
            print("\n> ", end="")
            user_input = input()
            if user_input in ['/exit', 'exit']:
                bye()
                break
            
            # Stream response with Langfuse tracing
            for chunk in rag_chain.stream(user_input, {"callbacks": [handler]}):
                print(chunk, end="", flush=True)
                
    except EOFError:
        bye()
    except KeyboardInterrupt:
        bye()

def bye():
    print('\n👋 So long, farewell!')
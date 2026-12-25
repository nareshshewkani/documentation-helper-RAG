import os

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

if __name__ == "__main__":
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index_name = "langchain-docs"

    if pc.has_index(index_name):
        print(f"Index '{index_name}' already exists. Deleting and recreating it...")
        
        # Delete the existing index
        pc.delete_index(name=index_name)
        
    else:
        pc.create_index(
            name=index_name,
            # dimension=1536,  # the size of OpenAI's text-embedding-3-small vectors
            dimension=1024, # size for qwen3-embedding:0.6b (open source-running using Ollama)
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        print(f"Index '{index_name}' created")


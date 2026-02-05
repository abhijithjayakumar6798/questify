from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import uvicorn
from src.chain import get_rag_chain
from src.ingest import load_data, split_text
from src.vectorstore import get_embeddings, create_vector_store
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    prompt: str

def initialize_rag():
    index_name = "adhd-bot"
    embeddings = get_embeddings()
    vectorstore = PineconeVectorStore.from_existing_index(
        index_name=index_name,
        embedding=embeddings
    )
    retriever = vectorstore.as_retriever()
    rag_chain = get_rag_chain(retriever)
    return rag_chain

# Global variable for the chain
rag_chain = initialize_rag()

@app.post("/chat")
async def chat(request: ChatRequest):
    response = rag_chain.invoke({"input": request.prompt})
    return {"response": response["answer"]}

@app.post("/ingest")
async def ingest_data():
    data_path = "data"
    documents = load_data(data_path)
    text_chunks = split_text(documents)
    create_vector_store(text_chunks)
    return {"message": "Data ingested successfully"}

# THIS PART IS IMPORTANT TO RUN IT
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
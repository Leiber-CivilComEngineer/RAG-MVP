from fastapi import FastAPI, UploadFile, File
from dotenv import load_dotenv

from app.services.pdf_loader import load_pdf
from app.services.chunker import split_documents
from app.services.embedding_service import get_embedding_model
from app.services.vector_store import create_vector_store
from app.services.rag_pipeline import stream_answer

from fastapi.responses import StreamingResponse


import shutil
import os

# Load environment variables
load_dotenv()

app = FastAPI()

# Global vector store
vector_store = None

# Load embedding model once
embedding_model = get_embedding_model()

@app.get("/")
def root():

    return{
        "message": "rag api is running"
    }

@app.post("/upload")
def upload_file(file: UploadFile = File(...)):
    
    global vector_store

    # Save uploaded PDF
    file_path = f"data/pdfs/{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Load PDF
    documents = load_pdf(file_path)

    # Chunk documents
    chunks = split_documents(documents)

    # Create vector DB
    vector_store = create_vector_store(
        chunks,
        embedding_model
    )

    return {
        "message": f"{file.filename} uploaded successfully",
        "chunks": len(chunks)
    }

@app.get("/ask")
def ask(query: str):

    global vector_store

    if vector_store is None:
        return {
            "error": "Please upload a PDF first"
        }
    
    return StreamingResponse(
        stream_answer(
            vector_store,
            query
        ),
        media_type="text/plain"
    )




# if __name__ == "__main__":

#     def fun():
#         print("A")
#         yield 1
#         print("B")
#         yield 2
#         print("C")
    
#     x = fun()
#     print(f"Fun x is {type(x)}")
    
#     for i in range(3):
#         # print(x)
#         next(x)

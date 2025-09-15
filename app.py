import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from PyPDF2 import PdfReader
from docx import Document
from langchain_community.embeddings.openai import OpenAIEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.chat_models import ChatOpenAI
from dotenv import load_dotenv    
import uvicorn


load_dotenv()

app = FastAPI()

PDF_PATH = "./AI_and_Cancer_Detection.pdf"
DOCX_PATH = "./AI_and_Cancer_Detection.docx"

splitter = CharacterTextSplitter(
    separator="\n",
    chunk_size=1200,
    chunk_overlap=200,
    length_function=len
)

embeddings = OpenAIEmbeddings()
model = ChatOpenAI(model="gpt-4o-mini", max_tokens=1024, temperature=0.5, model_kwargs={"top_p": 0.5})

def load_pdf():
    try:
        reader = PdfReader(PDF_PATH)
        text = ''
        for page in reader.pages:
            content = page.extract_text()
            if content:
                text += content
        if not text:
            raise ValueError("No text extracted from PDF")
        texts = splitter.split_text(text)
        db = FAISS.from_texts(texts, embeddings)
        if not db.index.ntotal:
            raise ValueError("Empty FAISS index for PDF")
        return db
    except Exception as e:
        raise Exception(f"PDF error: {str(e)}")

def load_docx():
    try:
        doc = Document(DOCX_PATH)
        text = ''
        for para in doc.paragraphs:
            text += para.text + '\n'
        if not text:
            raise ValueError("No text extracted from DOCX")
        texts = splitter.split_text(text)
        db = FAISS.from_texts(texts, embeddings)
        if not db.index.ntotal:
            raise ValueError("Empty FAISS index for DOCX")
        return db
    except Exception as e:
        raise Exception(f"DOCX error: {str(e)}")

pdf_db = load_pdf()
docx_db = load_docx()

chain = load_qa_chain(model, chain_type="stuff")

class Query(BaseModel):
    query: str    
    @classmethod
    def query_must_not_be_empty(cls, v):
        if not v.strip():
            raise ValueError("Query cannot be empty")
        return v
@app.post("/query/pdf")
async def query_pdf(req: Query):
    try:
        docs = pdf_db.similarity_search(req.query, k=4)
        res = chain.run(input_documents=docs, question=req.query)
        return {
            "response": res
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF query error: {str(e)}")

@app.post("/query/docx")
async def query_docx(req: Query):
    try:
        docs = docx_db.similarity_search(req.query, k=4)
        res = chain.run(input_documents=docs, question=req.query)
        return {
            "response": res
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DOCX query error: {str(e)}")
    
@app.post("/query/both")
async def query_both_sources(req: Query):
    """Query both PDF and DOCX files and return combined result."""
    try:        
        pdf_docs = pdf_db.similarity_search(req.query, k=2)
        docx_docs = docx_db.similarity_search(req.query, k=2)
        
        all_docs = pdf_docs + docx_docs
        
        if not all_docs:
            return {
                "response": "No relevant information found in either document."
            }
        
        response = chain.run(input_documents=all_docs, question=req.query)
        
        return {
            "response": response
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Combined query error: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)
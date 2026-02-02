from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
from rag_chain import app as graph_app
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="TechGear RAG Chatbot")

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    response: str
    classification: str = None

@app.post("/chat", response_model=QueryResponse)
async def chat_endpoint(request: QueryRequest):
    """
    Endpoint to interact with the RAG chatbot.
    """
    try:
        # Invoke the LangGraph workflow
        result = graph_app.invoke({"question": request.query})
        
        return QueryResponse(
            response=result.get("response", "No response generated."),
            classification=result.get("classification")
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

@app.get("/")
async def root():
    return FileResponse("index.html")

if __name__ == "__main__":
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from chatbot import load_chatbot

app = FastAPI(title="DSA Chatbot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Starting DSA Chatbot...")
chain = load_chatbot()

class QuestionRequest(BaseModel):
    question: str

class AnswerResponse(BaseModel):
    answer: str
    sources: list[str]

@app.get("/")
async def serve_frontend():
    return FileResponse("index.html")

@app.post("/ask", response_model=AnswerResponse)
async def ask_question(req: QuestionRequest):
    result = chain({"question": req.question})
    sources = list(set([
        doc.page_content[:80] + "..."
        for doc in result.get("source_documents", [])
    ]))
    return AnswerResponse(answer=result["answer"], sources=sources)

@app.delete("/reset")
async def reset_memory():
    chain.memory.clear()
    return {"message": "Conversation memory cleared"}

@app.get("/health")
async def health():
    return {"status": "ok"}
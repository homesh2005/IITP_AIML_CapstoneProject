from fastapi import FastAPI

from graph import retrieve_documents
from schemas import QuestionRequest, AnswerResponse

app = FastAPI(title="Zepto Support Assistant")


@app.get("/")
def home():
    return {
        "message": "Zepto Support Assistant API is Running!"
    }


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):

    context = retrieve_documents(request.question)

    if context.strip() == "":
        return AnswerResponse(
            answer="I don't have enough information from the Zepto policy documents.",
            sources=[],
            confidence=0.0
        )

    return AnswerResponse(
        answer=context,
        sources=["doc_01"],
        confidence=1.0
    )
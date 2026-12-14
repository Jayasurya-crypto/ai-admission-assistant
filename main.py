
import os
import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv(override=True)

API_KEY = os.getenv("OPENAI_API_KEY")

# Initialize OpenAI
client = OpenAI(api_key=API_KEY) if API_KEY else None

# Create application
app = FastAPI(title="AdmitAI - AI Admission Assistant")

# Frontend configuration
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Question(BaseModel):
    question: str


# Homepage
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
    )


# AI Chatbot
@app.post("/chat")
async def chat(data: Question):

    if not client:
        raise HTTPException(
            status_code=500,
            detail="OpenAI API key is missing. Check your .env file."
        )

    if not data.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    prompt = f"""
You are AdmitAI, an intelligent college admission assistant.

Help students with:
1. College admissions
2. Tamil Nadu engineering admissions
3. TNEA counselling
4. Course selection
5. Eligibility criteria
6. College fees and scholarships
7. Required documents
8. College comparisons
9. Entrance examinations
10. Admission procedures

Give simple, accurate and student-friendly answers.
Use headings and bullet points.
Explain procedures step by step.
Never invent fees, cutoffs or deadlines.
Recommend checking official college websites.

Student Question:
{data.question}
"""

    try:
        response = client.responses.create(
            model="gpt-5.5",
            input=prompt
        )

        answer = response.output_text

        if not answer:
            raise ValueError("Empty response from OpenAI")

        return {"answer": answer}

    except Exception as e:
        logger.exception("OpenAI API error")
        raise HTTPException(
            status_code=502,
            detail="Unable to generate an answer right now. Please try again."
        )


# Health check
@app.get("/health")
async def health():
    return {
        "status": "running",
        "ai_service": "OpenAI",
        "api_key_configured": bool(API_KEY)
    }

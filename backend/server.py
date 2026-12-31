import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from analysisengine.analyser import analyse

app = FastAPI(title="BriefReady API")

origins = [
    origin.strip()
    for origin in os.getenv(
        "FRONTEND_ORIGINS",
        "http://127.0.0.1:5500"
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class BriefRequest(BaseModel):
    message: str


@app.get("/")
def read_root():
    return {"message": "BriefReady is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/analyze")
def analyze_message(request: BriefRequest):
    try:
        return analyse(request.message)
    except Exception as error:
        print(f"Analysis failed: {error}")
        raise HTTPException(
            status_code=502,
            detail="AI analysis is temporarily unavailable."
        )

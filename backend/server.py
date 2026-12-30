from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from analysisengine.analyser import analyse

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class BriefRequest(BaseModel):
    message: str


@app.get("/")
def read_root():
    return {"message": "BriefReady is running"}


@app.post("/analyze")
def analyze_message(request: BriefRequest):
    return analyse(request.message)

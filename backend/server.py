from fastapi import FastAPI
from pydantic import BaseModel

from analysisengine.analyser import analyse

app = FastAPI()


class BriefRequest(BaseModel):
    message: str


@app.get("/")
def read_root():
    return {"message": "BriefReady is running"}


@app.post("/analyze")
def analyze_message(request: BriefRequest):
    return analyse(request.message)
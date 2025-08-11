from typing import Union, List
from pydantic import BaseModel

from fastapi import FastAPI
from sbert import similarity_calculator

app = FastAPI()


class SimilarityRequest(BaseModel):
    target: str
    candidates: List[str]
    
def convert_similarities(data):
    return [
        {'text': item['text'], 'similarity': float(item['similarity'])}
        for item in data
    ]


@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.post("/similarity")
def find_similarity(request: SimilarityRequest):
    results = similarity_calculator.find_most_similar(request.target, request.candidates)
    print(f"results: {results}")
    return {"results": convert_similarities(results)}


@app.get("/items/{item_id}")
def read_item(item_id: int, q: Union[str, None] = None):
    return {"item_id": item_id, "q": q}
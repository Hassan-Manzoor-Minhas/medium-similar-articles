
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import joblib, numpy as np
from sklearn.metrics.pairwise import linear_kernel

vec, X, meta = joblib.load("index.joblib")
app = FastAPI(title="Similar Medium Articles API")

def find_similar(query, k=10):
    sims = linear_kernel(vec.transform([query]), X).ravel()
    top = [i for i in np.argsort(sims)[::-1][:50] if sims[i] > 0]
    top = sorted(top, key=lambda i: meta.iloc[i]["claps"], reverse=True)[:k]
    return [{"title": meta.iloc[i]["title"], "url": meta.iloc[i]["url"],
             "claps": int(meta.iloc[i]["claps"])} for i in top]

class Query(BaseModel):
    text: Optional[str] = None
    keywords: Optional[List[str]] = None

@app.get("/")
def home():
    return {"message": "Use POST /similar with text or keywords, or GET /search?q=your topic"}

@app.get("/search")
def search(q: str):
    return find_similar(q)

@app.post("/similar")
def similar(q: Query):
    query = (q.text or "") + " " + " ".join(q.keywords or [])
    if not query.strip():
        return {"error": "Provide text or keywords"}
    return find_similar(query)

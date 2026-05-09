# pyrefly: ignore [missing-import]
from fastapi import FastAPI, Query, HTTPException
# pyrefly: ignore [missing-import]
from fastapi.middleware.cors import CORSMiddleware
# pyrefly: ignore [missing-import]
from fastapi.staticfiles import StaticFiles
# pyrefly: ignore [missing-import]
from fastapi.responses import FileResponse
from typing import List, Optional
import os
from main import SearchEngine
# pyrefly: ignore [missing-import]
import uvicorn

app = FastAPI(title="Search Engine API")

# Enable CORS for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Search Engine
engine = SearchEngine()

@app.get("/api/search")
def search(
    q: str = Query(..., description="Search query"),
    mode: str = Query("TF-IDF + Cosine Similarity", description="Search mode: TDM, Inverted Index, TF-IDF + Cosine Similarity"),
    category: str = Query("All", description="Category filter")
):
    indices = engine.search(q, mode, category)
    results = []
    for idx in indices:
        results.append({
            "id": idx,
            "category": engine.labels[idx],
            "excerpt": engine.docs[idx][:200] + "..." if len(engine.docs[idx]) > 200 else engine.docs[idx]
        })
    return {"results": results, "count": len(results)}

@app.get("/api/document/{doc_id}")
def get_document(doc_id: int):
    if 0 <= doc_id < len(engine.docs):
        return {
            "id": doc_id,
            "category": engine.labels[doc_id],
            "content": engine.docs[doc_id]
        }
    raise HTTPException(status_code=404, detail="Document not found")

@app.get("/api/categories")
def get_categories():
    return ["All"] + sorted(list(set(engine.labels)))

# Serve static files from the frontend/dist directory
frontend_path = os.path.join(os.getcwd(), "frontend", "dist")

if os.path.exists(frontend_path):
    app.mount("/", StaticFiles(directory=frontend_path, html=True), name="static")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        return FileResponse(os.path.join(frontend_path, "index.html"))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

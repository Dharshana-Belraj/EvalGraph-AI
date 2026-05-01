# main.py
from __future__ import annotations

import hashlib
import time
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from agents.graph  import EVAL_GRAPH
from agents.state  import EvalState
from core.models   import FeedbackRequest, FeedbackResponse, RebuildRequest
from core.retrieval import rebuild_index_logic   # extracted helper
from core.models import StaticMetrics

app = FastAPI(title="Code Feedback API", version="3.0.0")
app.add_middleware(CORSMiddleware,
                  allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.post("/feedback", response_model=FeedbackResponse)
async def feedback(req: FeedbackRequest):
    t0         = time.time()
    request_id = hashlib.md5(f"{req.code}{t0}".encode()).hexdigest()[:10]

    initial_state: EvalState = {
        "code":           req.code,
        "language":       req.language,
        "api_key":        req.api_key,
        "include_teach":  req.include_teach,
        "include_quiz":   req.include_quiz,
        "top_k":          req.top_k,
        "previous_score": req.previous_score,
        "previous_code":  req.previous_code,
        # intermediates start as None
        "metrics":        None,
        "retrieved":      None,
        "llm_result":     None,
        "raw_issues":     None,
        "teaching_map":   None,
        "quiz_data":      None,
        "diff_data":      None,
        "response":       None,
        "error":          None,
    }

    try:
        final_state = await EVAL_GRAPH.ainvoke(initial_state)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    if final_state.get("error"):
        raise HTTPException(status_code=500, detail=final_state["error"])

    result = final_state["response"]
    result["request_id"]         = request_id
    result["processing_time_ms"] = round((time.time() - t0) * 1000, 1)

    return FeedbackResponse(**result)


@app.post("/rebuild-index")
async def rebuild_index(req: RebuildRequest):
    return await rebuild_index_logic(req.api_key)


@app.get("/health")
async def health():
    from core.retrieval import RULES, EMBEDDINGS
    return {
        "status":      "ok",
        "rules_count": len(RULES),
        "index_dim":   int(EMBEDDINGS.shape[1]),
        "backend":     "sklearn NearestNeighbors",
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
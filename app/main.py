"""
FinGraph FastAPI Backend

Exposes endpoints for the LangGraph multi-agent system.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uuid
import logging

from app.graph.graph import graph
from app.config import get_settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="FinGraph API",
    description="Multi-Agent Financial Research Platform",
    version="1.0.0"
)

# Allow Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Simple in-memory job store for async processing (use Redis in production)
jobs = {}

class AnalyzeRequest(BaseModel):
    query: str
    
class AnalyzeResponse(BaseModel):
    job_id: str
    status: str

@app.get("/api/health")
def health_check():
    return {"status": "ok", "version": "1.0.0"}

def run_analysis(job_id: str, query: str):
    """Background task to run the LangGraph workflow."""
    try:
        jobs[job_id]["status"] = "running"
        
        config = {"configurable": {"thread_id": job_id}}
        
        # Initial state
        initial_state = {
            "query": query,
            "errors": [],
            "messages": []
        }
        
        # Run graph
        final_state = graph.invoke(initial_state, config=config)
        
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["result"] = final_state
        
    except Exception as e:
        logger.error(f"Analysis failed for job {job_id}: {e}")
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)

@app.post("/api/analyze", response_model=AnalyzeResponse)
def start_analysis(request: AnalyzeRequest, background_tasks: BackgroundTasks):
    """Start a new analysis job."""
    job_id = str(uuid.uuid4())
    jobs[job_id] = {"status": "pending", "query": request.query}
    
    background_tasks.add_task(run_analysis, job_id, request.query)
    
    return {"job_id": job_id, "status": "pending"}

@app.get("/api/analyze/{job_id}")
def get_analysis_status(job_id: str):
    """Poll for analysis results."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
        
    job = jobs[job_id]
    
    # We only return the full state when completed to save bandwidth
    if job["status"] == "completed":
        # Extract the key deliverables
        result = job.get("result", {})
        return {
            "status": "completed",
            "report": result.get("final_analysis", ""),
            "confidence_score": result.get("confidence_score", 0),
            "decision": result.get("decision", "neutral"),
            "market_data": result.get("market_data", {}),
            "technical_indicators": result.get("technical_indicators", {}),
            "risk_metrics": result.get("risk_metrics", {})
        }
        
    return {"status": job["status"]}

@app.get("/api/analyze/{job_id}/why")
def get_analysis_evidence(job_id: str):
    """Get the decision evidence trail ('Ask Why?')."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
        
    job = jobs[job_id]
    
    if job["status"] != "completed":
        raise HTTPException(status_code=400, detail="Job is not completed yet")
        
    result = job.get("result", {})
    return {
        "decision": result.get("decision", "neutral"),
        "confidence_score": result.get("confidence_score", 0),
        "evidence": result.get("decision_evidence", [])
    }

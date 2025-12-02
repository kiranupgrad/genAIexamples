"""
FastAPI Backend for Log Analysis Multi-Agent RAG System
Provides REST API endpoints for log file analysis using NVIDIA AI
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import os
import shutil
import uuid
from datetime import datetime
import bat_ai

app = FastAPI(
    title="Log Analysis AI API",
    description="Multi-Agent RAG System for Log File Analysis powered by NVIDIA AI",
    version="1.0.0"
)

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directory for uploaded files
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# In-memory storage for sessions and analysis results
sessions = {}


class QuestionRequest(BaseModel):
    question: str
    session_id: str


class AnalysisResponse(BaseModel):
    session_id: str
    question: str
    answer: str
    timestamp: str


class SessionInfo(BaseModel):
    session_id: str
    filename: str
    file_path: str
    created_at: str


class HealthResponse(BaseModel):
    status: str
    message: str


def process_log_analysis(question: str, file_path: str) -> str:
    """
    Process the log analysis using the multi-agent RAG system
    """
    inputs = {"question": question, "path": file_path}
    generation = None
    
    for output in bat_ai.app.stream(inputs):
        for key, value in output.items():
            pass
        generation = value.get("generation", "")
    
    if generation:
        return generation.replace('\n', ' ').strip()
    return "Unable to generate analysis. Please try again."


@app.get("/", response_model=HealthResponse)
async def root():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        message="Log Analysis AI API is running"
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Detailed health check"""
    return HealthResponse(
        status="healthy",
        message="All systems operational"
    )


@app.post("/upload", response_model=SessionInfo)
async def upload_log_file(file: UploadFile = File(...)):
    """
    Upload a log file for analysis.
    Returns a session_id to use for subsequent queries.
    """
    # Validate file extension
    allowed_extensions = ['.log', '.txt', '.json', '.csv']
    file_ext = os.path.splitext(file.filename)[1].lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed types: {', '.join(allowed_extensions)}"
        )
    
    # Generate unique session ID
    session_id = str(uuid.uuid4())
    
    # Save the uploaded file
    file_path = os.path.join(UPLOAD_DIR, f"{session_id}_{file.filename}")
    
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")
    
    # Store session info
    session_info = {
        "session_id": session_id,
        "filename": file.filename,
        "file_path": file_path,
        "created_at": datetime.now().isoformat(),
        "chat_history": []
    }
    sessions[session_id] = session_info
    
    return SessionInfo(
        session_id=session_id,
        filename=file.filename,
        file_path=file_path,
        created_at=session_info["created_at"]
    )


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_log(request: QuestionRequest):
    """
    Analyze the uploaded log file with a specific question.
    Requires a valid session_id from a previous upload.
    """
    session_id = request.session_id
    question = request.question
    
    # Validate session
    if session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found. Please upload a log file first."
        )
    
    session = sessions[session_id]
    file_path = session["file_path"]
    
    # Check if file still exists
    if not os.path.exists(file_path):
        raise HTTPException(
            status_code=404,
            detail="Log file not found. Please upload again."
        )
    
    try:
        # Process the analysis
        answer = process_log_analysis(question, file_path)
        
        # Store in chat history
        chat_entry = {
            "question": question,
            "answer": answer,
            "timestamp": datetime.now().isoformat()
        }
        session["chat_history"].append(chat_entry)
        
        return AnalysisResponse(
            session_id=session_id,
            question=question,
            answer=answer,
            timestamp=chat_entry["timestamp"]
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {str(e)}"
        )


@app.get("/sessions/{session_id}/history")
async def get_chat_history(session_id: str):
    """
    Get the chat history for a specific session.
    """
    if session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found."
        )
    
    session = sessions[session_id]
    return {
        "session_id": session_id,
        "filename": session["filename"],
        "chat_history": session["chat_history"]
    }


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """
    Delete a session and its associated files.
    """
    if session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found."
        )
    
    session = sessions[session_id]
    file_path = session["file_path"]
    
    # Delete the file
    if os.path.exists(file_path):
        os.remove(file_path)
    
    # Remove session from memory
    del sessions[session_id]
    
    return {"message": "Session deleted successfully", "session_id": session_id}


@app.get("/sessions")
async def list_sessions():
    """
    List all active sessions.
    """
    return {
        "sessions": [
            {
                "session_id": sid,
                "filename": info["filename"],
                "created_at": info["created_at"],
                "message_count": len(info["chat_history"])
            }
            for sid, info in sessions.items()
        ]
    }


# Quick analysis endpoint (upload + analyze in one call)
class QuickAnalysisRequest(BaseModel):
    question: Optional[str] = "Analyze the log file and find the failure messages"


@app.post("/quick-analyze")
async def quick_analyze(
    file: UploadFile = File(...),
    question: str = "Analyze the log file and find the failure messages"
):
    """
    Quick analysis: Upload and analyze a log file in a single request.
    """
    # First upload the file
    upload_response = await upload_log_file(file)
    
    # Then analyze it
    analysis_request = QuestionRequest(
        question=question,
        session_id=upload_response.session_id
    )
    
    analysis_response = await analyze_log(analysis_request)
    
    return {
        "session_id": upload_response.session_id,
        "filename": upload_response.filename,
        "question": question,
        "answer": analysis_response.answer,
        "timestamp": analysis_response.timestamp
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)


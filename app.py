# main.py
import os
import io
import google.generativeai as genai
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Dict

# --- Configuration ---
# Load environment variables from a .env file
load_dotenv()

# Make sure to set your GOOGLE_API_KEY in the .env file
# For example: GOOGLE_API_KEY="YOUR_API_KEY"
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("No GOOGLE_API_KEY found. Please create a .env file and set the environment variable.")

genai.configure(api_key=GOOGLE_API_KEY)

# --- FastAPI App Initialization ---
app = FastAPI(
    title="Intelligent Chatbot API",
    description="An API for a chatbot that can process documents.",
    version="1.2.0"
)

# --- CORS Middleware ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Pydantic Models for Request Bodies ---
class ChatRequest(BaseModel):
    message: str
    session_id: str

# --- Session Management ---
# This dictionary will store file resources for each user session.
# In a production app, consider using a more persistent storage like Redis.
sessions: Dict[str, Dict] = {}

# --- API Endpoints ---

@app.post("/upload/")
async def upload_file(session_id: str = Form(...), file: UploadFile = File(...)):
    """
    Handles file uploads and associates them with a session ID.
    """
    try:
        contents = await file.read()
        
        # The genai.upload_file function expects a file-like object for its 'path' argument 
        # when uploading from memory. We create one using io.BytesIO from the file contents.
        file_like_object = io.BytesIO(contents)
        
        print(f"Uploading file {file.filename} for session {session_id}")
        # Use the Files API to upload the document. This is more broadly compatible.
        uploaded_file = genai.upload_file(
            path=file_like_object, 
            display_name=file.filename,
            mime_type=file.content_type
        )

        # Create session if it doesn't exist
        if session_id not in sessions:
            sessions[session_id] = {}

        # Store the file resource in the user's session
        sessions[session_id]["file_name"] = file.filename
        sessions[session_id]["file_resource"] = uploaded_file
        print(f"File context stored for session {session_id}")

        return {"message": f"File '{file.filename}' is ready. You can now ask questions about it."}

    except Exception as e:
        print(f"Error during upload for session {session_id}: {e}")
        raise HTTPException(status_code=500, detail=f"An error occurred during file upload: {e}")


@app.post("/chat/")
async def chat(request: ChatRequest):
    """
    Handles chat messages using the file context from the user's session.
    """
    try:
        # System instruction to guide the model's behavior for better output
        system_instruction = """
        You are a helpful and friendly assistant. Your task is to answer questions based on the provided document.
        Please provide a clear, clean, and human-like response in well-structured paragraphs.
        If summarizing or listing key points, please use bullet points for readability.
        Analyze the user's question and the document content to provide a conversational and informative answer, not just raw text extraction.
        """
        
        model = genai.GenerativeModel(
            'gemini-2.0-flash',
            system_instruction=system_instruction
        )
        
        prompt_parts = [request.message]
        
        # Check if there is a file in the current session
        session_data = sessions.get(request.session_id)
        if session_data and "file_resource" in session_data:
            print(f"Using file '{session_data['file_name']}' for chat in session {request.session_id}")
            # Add the uploaded file resource to the prompt
            prompt_parts.insert(0, session_data["file_resource"])
        else:
            # Handle cases where the user asks a question without uploading a file
            print(f"No file context found for session {request.session_id}")
            return {"response": "It looks like you haven't uploaded a document yet. Please upload a file, and I'll be happy to answer your questions about it."}

        response = model.generate_content(prompt_parts)

        return {"response": response.text}

    except Exception as e:
        print(f"Error during chat for session {request.session_id}: {e}")
        raise HTTPException(status_code=500, detail=f"An error occurred while generating a response: {e}")


@app.get("/")
def read_root():
    return {"message": "Welcome to the Intelligent Chatbot API"}

# --- Running the App ---
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

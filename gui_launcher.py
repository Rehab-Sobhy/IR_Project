# pyrefly: ignore [missing-import]
import eel
import os
import threading
from app import app
# pyrefly: ignore [missing-import]
import uvicorn
from main import SearchEngine

# Initialize search engine (shared with FastAPI)
# Note: app.py already initializes its own, but for Eel we can either 
# bridge to FastAPI or just use Eel's own exposure.
# Given the user wants a GUI, I'll use Eel to serve the frontend dist.

eel.init('frontend/dist')

# Start FastAPI in a separate thread for the API calls
def run_fastapi():
    uvicorn.run(app, host="127.0.0.1", port=8000)

if __name__ == "__main__":
    # Start the backend server
    threading.Thread(target=run_fastapi, daemon=True).start()
    
    # Start Eel (opens a Chrome window in --app mode)
    try:
        # We point to the same index.html
        eel.start('index.html', size=(1200, 850), port=8080)
    except (SystemExit, KeyboardInterrupt):
        pass

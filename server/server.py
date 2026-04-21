import os
import sqlite3
import json
import aiofiles
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, Form, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from typing import List, Set

app = FastAPI(title="Security Hub - Laptop")

# --- CONFIG & STORAGE ---
UPLOAD_DIR = "stored_detections"
DB_PATH = "detections.db"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# --- DATABASE SETUP ---
def init_db():
    conn = sqlite3.connect(DB_PATH)
    curr = conn.cursor()
    curr.execute('''CREATE TABLE IF NOT EXISTS alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        objects TEXT,
        confidence TEXT,
        bbox TEXT,
        image_path TEXT
    )''')
    conn.commit()
    conn.close()

init_db()

# --- WEBSOCKET STATE ---
class ConnectionManager:
    def __init__(self):
        self.active_connections: Set[WebSocket] = set()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.add(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            await connection.send_json(message)

manager = ConnectionManager()

# --- ENDPOINTS ---

@app.post("/upload-alert")
async def receive_alert(
    data: str = Form(...), 
    image: UploadFile = File(...)
):
    """Receives data from Raspberry Pi"""
    payload = json.loads(data)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_name = f"alert_{timestamp}.jpg"
    file_path = os.path.join(UPLOAD_DIR, file_name)

    # 1. Save Image
    async with aiofiles.open(file_path, 'wb') as out_file:
        content = await image.read()
        await out_file.write(content)

    # 2. Save to DB
    conn = sqlite3.connect(DB_PATH)
    curr = conn.cursor()
    curr.execute("INSERT INTO alerts (timestamp, objects, confidence, bbox, image_path) VALUES (?, ?, ?, ?, ?)",
                 (payload['timestamp'], json.dumps(payload['objects']), 
                  json.dumps(payload['confidence']), json.dumps(payload['detections']), file_path))
    conn.commit()
    conn.close()

    # 3. Broadcast to Web UI via WebSocket
    ui_payload = {
        "type": "DETECTION_ALERT",
        "timestamp": payload['timestamp'],
        "objects": payload['objects'],
        "confidence": payload['confidence'],
        "image_url": f"/get-image/{file_name}"
    }
    await manager.broadcast(ui_payload)
    return {"status": "recorded"}

@app.get("/get-image/{name}")
async def get_image(name: str):
    return FileResponse(os.path.join(UPLOAD_DIR, name))

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text() # Keep alive
    except WebSocketDisconnect:
        manager.disconnect(websocket)

@app.get("/")
async def get_ui():
    return FileResponse("web_app.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
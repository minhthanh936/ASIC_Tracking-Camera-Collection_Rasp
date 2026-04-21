import cv2
import time
import json
import requests
import threading
from datetime import datetime
from ultralytics import YOLO

# --- CONFIG ---
LAPTOP_IP = "192.168.3.120"  # <--- REPLACE WITH YOUR LAPTOP'S IP
UPLOAD_URL = f"http://192.168.3.120:8000/upload-alert"
MODEL_PATH = "best.pt"
CONF_THRESHOLD = 0.5
DETECTION_INTERVAL = 0.5 # Seconds between AI checks

# Load Model
model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(0) # USB Webcam

def process_and_send(frame, results):
    """Draws boxes and sends to laptop"""
    annotated_frame = frame.copy()
    detections = []
    objects_found = []
    confidences = []

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf > CONF_THRESHOLD:
                cls = int(box.cls[0])
                label = model.names[cls]
                xyxy = box.xyxy[0].tolist() # [x1, y1, x2, y2]
                
                detections.append({"object": label, "bbox": xyxy, "confidence": conf})
                objects_found.append(label)
                confidences.append(conf)

                # Draw on frame
                cv2.rectangle(annotated_frame, (int(xyxy[0]), int(xyxy[1])), 
                              (int(xyxy[2]), int(xyxy[3])), (0, 255, 0), 2)

    if detections:
        # Encode image
        _, img_encoded = cv2.imencode('.jpg', annotated_frame)
        
        # Prepare Data
        payload = {
            "timestamp": datetime.now().isoformat(),
            "objects": objects_found,
            "confidence": confidences,
            "detections": detections
        }

        # POST to Laptop
        try:
            files = {'image': ('image.jpg', img_encoded.tobytes(), 'image/jpeg')}
            data = {'data': json.dumps(payload)}
            requests.post(UPLOAD_URL, data=data, files=files, timeout=2)
            print(f"🚨 Sent alert: {objects_found}")
        except Exception as e:
            print(f"❌ Failed to send: {e}")

print("🚀 Starting RPi Detection...")
try:
    while True:
        ret, frame = cap.read()
        if not ret: break

        # Run YOLO
        results = model(frame, verbose=False)
        
        # Process in a thread so camera doesn't lag
        threading.Thread(target=process_and_send, args=(frame, results)).start()
        
        time.sleep(DETECTION_INTERVAL)

except KeyboardInterrupt:
    cap.release()
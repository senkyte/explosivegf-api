# app.py
import cv2
import numpy as np
import os
import asyncio
import websockets
import json
from websockets.asyncio.server import serve
from PIL import Image

# Import transformers model
from transformers import AutoImageProcessor, AutoModelForImageClassification

# Load the model and processor
processor = AutoImageProcessor.from_pretrained("trpakov/vit-face-expression")
model = AutoModelForImageClassification.from_pretrained("trpakov/vit-face-expression")

# WebSocket port
PORT = 8765

# Shared data dictionary
data = {
        "expression": "neutral"
        }

# WebSocket handler - sends data to connected clients
async def handler(websocket):
    try:
        while True:
            # Send the current face value to the client
            await websocket.send(json.dumps(data))
            # Wait 50 milliseconds before sending again
            await asyncio.sleep(0.05)
    except websockets.exceptions.ConnectionClosed:
        # Print message when client disconnects
        print("CLIENT DISCONNECTED")

# WebSocket server setup
async def servermain():
    async with serve(handler, "localhost", PORT):
        print(f"WebSocket running on ws://localhost:{PORT}")
        await asyncio.Future()

# Facial expression labels (based on model's output)
EXPRESSION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# Load OpenCV's face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Open the webcam (0 = default camera)
cap = cv2.VideoCapture(0)

print("Press 'q' to quit")

# Main loop for face detection and prediction
async def mainloop():
    while True:
        # Read one frame from webcam
        ret, frame = cap.read()
        if not ret:
            # Exit if camera fails
            break
        
        # Convert color image to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect all faces in the image
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        # Check if at least one face was found
        if len(faces) > 0:
            # Get the first face's position
            x, y, w, h = faces[0]
            
            # Cut out the face region from the original color frame
            face_rgb = frame[y:y+h, x:x+w]
            
            # Convert from BGR (OpenCV format) to RGB (PIL format)
            face_rgb = cv2.cvtColor(face_rgb, cv2.COLOR_BGR2RGB)
            
            # Convert numpy array to PIL Image
            pil_image = Image.fromarray(face_rgb)
            
            # Preprocess the image using the model's processor
            inputs = processor(images=pil_image, return_tensors="pt")
            
            # Get predictions from the model
            outputs = model(**inputs)
            logits = outputs.logits
            
            # Find which class has highest probability
            predicted_class = logits.argmax(-1).item()
            
            # Get the probabilities for all classes
            probabilities = logits.softmax(-1)[0]
            confidence = probabilities[predicted_class].item()
            
            # Get the emotion name
            expression = EXPRESSION_LABELS[predicted_class]
            
            # Update the shared data dictionary with the predicted class
            data["faceValue"] = predicted_class
            
            # Draw green rectangle around the face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Write emotion and confidence above the rectangle
            cv2.putText(frame, f"{expression}: {confidence:.2f}", 
                       (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
            # Print results to console
            print(f"Class: {predicted_class}, Expression: {expression}, Confidence: {confidence:.2f}")
            data["expression"] = expression
        else:
            # No face detected, reset to 0
            data["faceValue"] = -1
        
        # Display the video frame in a window
        cv2.imshow('Facial Expression Detection', frame)
        
        # Check if 'q' key was pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            # Exit the loop
            break
        
        # Small delay to prevent blocking (allows asyncio to run)
        await asyncio.sleep(0.01)

    # Close the webcam
    cap.release()
    # Close all OpenCV windows
    cv2.destroyAllWindows()

# Main function that runs both tasks concurrently
async def main():
    # Run WebSocket server and face detection loop at the same time
    await asyncio.gather(
        servermain(),  # WebSocket server
        mainloop()     # Face detection loop
    )

# Entry point - only runs if this file is executed directly
if __name__ == "__main__":
    # Start the async event loop
    asyncio.run(main())
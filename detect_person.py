import cv2
import numpy as np
import json
from alert import show_alert
import os

print("=== Missing Person Detection System ===")
print("1. Open Webcam")
print("2. Upload Video from Device")

choice = input("Enter your choice (1 or 2): ").strip()

# Select video source
if choice == "1":
    cap = cv2.VideoCapture(0)
    source_name = "Camera"
elif choice == "2":
    video_path = input("Enter full path of video file: ").strip()
    if not os.path.exists(video_path):
        print("❌ Video file not found")
        exit()
    cap = cv2.VideoCapture(video_path)
    source_name = "Video"
else:
    print("❌ Invalid choice")
    exit()

# Load model & data
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/face_trainer.yml")

label_map = np.load("trainer/labels.npy", allow_pickle=True).item()

with open("data/persons.json", "r") as f:
    persons = json.load(f)

face_cascade = cv2.CascadeClassifier(
    "haarcascade/haarcascade_frontalface_default.xml"
)

found_person = None   # track if anyone is found

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        id_, confidence = recognizer.predict(gray[y:y+h, x:x+w])

        # Lower confidence = better match
        if confidence < 60:
            name = label_map[id_]
            age = persons.get(name, {}).get("age", "N/A")

            found_person = (name, age)

            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(
                frame,
                f"{name}, Age: {age}",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,255,0),
                2
            )
        else:
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,0,255), 2)
            cv2.putText(
                frame,
                "Unknown",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,0,255),
                2
            )

    cv2.imshow("Missing Person Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# FINAL RESULT
if found_person:
    name, age = found_person
    message = (
        "MISSING PERSON FOUND\n"
        f"Name: {name}\n"
        f"Age: {age}\n"
        f"Detected in {source_name}"
    )
    show_alert(message)
    print(message)
else:
    print(f"No missing person found in the {source_name}")

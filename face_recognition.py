import cv2
import numpy as np
import json
from alert import show_alert

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/face_trainer.yml")

label_map = np.load("trainer/labels.npy", allow_pickle=True).item()

with open("data/persons.json", "r") as f:
    persons = json.load(f)

face_cascade = cv2.CascadeClassifier(
    "haarcascade/haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)
alerted = set()   # ensures alert is shown only once per person

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    status_text = "STATUS: PERSON NOT FOUND IN DATABASE"
    color = (0, 0, 255)

    for (x, y, w, h) in faces:
        id_, confidence = recognizer.predict(gray[y:y+h, x:x+w])

        if confidence < 60:
            name = label_map[id_]
            age = persons.get(name, {}).get("age", "N/A")

            status_text = (
                "STATUS: PERSON FOUND\n"
                f"Name: {name}\n"
                f"Age: {age}\n"
                "Detected in Camera"
            )
            color = (0, 255, 0)

            if name not in alerted:
                show_alert(
                    f"Person FOUND and DETECTED in camera\n"
                    f"Name: {name} | Age: {age}"
                )
                alerted.add(name)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    # Display multi-line text
    y0 = 30
    for i, line in enumerate(status_text.split("\n")):
        cv2.putText(
            frame,
            line,
            (20, y0 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    cv2.imshow("Missing Person Identification", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

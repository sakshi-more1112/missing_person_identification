import cv2
import os
import numpy as np

dataset_path = "dataset"
cascade_path = "haarcascade/haarcascade_frontalface_default.xml"

recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier(cascade_path)

faces = []
labels = []
label_map = {}
current_label = 0

for person_name in os.listdir(dataset_path):
    person_folder = os.path.join(dataset_path, person_name)
    if not os.path.isdir(person_folder):
        continue

    label_map[current_label] = person_name

    for img in os.listdir(person_folder):
        img_path = os.path.join(person_folder, img)
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue

        detected = face_cascade.detectMultiScale(image, 1.3, 5)
        for (x,y,w,h) in detected:
            faces.append(image[y:y+h, x:x+w])
            labels.append(current_label)

    current_label += 1

os.makedirs("trainer", exist_ok=True)
recognizer.train(faces, np.array(labels))
recognizer.save("trainer/face_trainer.yml")
np.save("trainer/labels.npy", label_map)

print("Model trained successfully")

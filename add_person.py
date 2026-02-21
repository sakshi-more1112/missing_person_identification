import os
import json
import shutil

print("=== ADD MISSING PERSON (IMAGE OR FOLDER) ===")

name = input("Enter missing person's name: ").strip()
age = input("Enter age: ").strip()
source_path = input("Enter path of image OR folder: ").strip()

# Remove quotes if pasted
source_path = source_path.strip('"').strip("'")

print("DEBUG: source_path =", source_path)

if not os.path.exists(source_path):
    print("❌ Path does not exist")
    exit()

dataset_path = "dataset"
person_path = os.path.join(dataset_path, name)
os.makedirs(person_path, exist_ok=True)

valid_ext = (".jpg", ".jpeg", ".png")
count = 0

# ✅ SINGLE IMAGE CASE
if os.path.isfile(source_path):
    print("DEBUG: Detected SINGLE IMAGE")
    if not source_path.lower().endswith(valid_ext):
        print("❌ Not a valid image file")
        exit()
    shutil.copy(source_path, person_path)
    count = 1

# ✅ FOLDER CASE
elif os.path.isdir(source_path):
    print("DEBUG: Detected FOLDER")
    for file in os.listdir(source_path):
        if file.lower().endswith(valid_ext):
            shutil.copy(
                os.path.join(source_path, file),
                os.path.join(person_path, file)
            )
            count += 1

else:
    print("❌ Path is neither file nor folder")
    exit()

if count == 0:
    print("❌ No valid images found")
    exit()

# Save details
os.makedirs("data", exist_ok=True)
data_file = "data/persons.json"

if os.path.exists(data_file):
    with open(data_file, "r") as f:
        persons = json.load(f)
else:
    persons = {}

persons[name] = {"age": age}

with open(data_file, "w") as f:
    json.dump(persons, f, indent=4)

print(f"✅ {name} added successfully with {count} image(s)")

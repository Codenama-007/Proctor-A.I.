from deepface import DeepFace
from joblib import dump
import os

known_faces = {}

dataset_path = "images"

for person in os.listdir(dataset_path):

    person_folder = os.path.join(dataset_path, person)

    if not os.path.isdir(person_folder):
        continue

    embeddings = []

    print(f"\nProcessing {person}")

    for image_name in os.listdir(person_folder):

        image_path = os.path.join(
            person_folder,
            image_name
        )

        try:
            result = DeepFace.represent(
                img_path=image_path,
                model_name="Facenet",
                enforce_detection=True
            )

            embeddings.append(
                result[0]["embedding"]
            )

            print(f"✓ {image_name}")

        except Exception as e:
            print(f"✗ Skipping {image_name}: {e}")

    if len(embeddings) > 0:
        known_faces[person] = embeddings
        print(
            f"{person}: "
            f"{len(embeddings)} embeddings saved"
        )
    else:
        print(
            f"{person}: No valid faces found"
        )

print("\nCreating Face Database...")

dump(
    known_faces,
    "face_database.joblib"
)

print("Database Successfully Created")
from ultralytics import YOLO
import cv2
import os
import numpy as np
from joblib import load
from deepface import DeepFace


def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)

    return np.dot(a, b) / (
        np.linalg.norm(a) *
        np.linalg.norm(b)
    )


# Load YOLO Model
model = YOLO("yolov8n.pt")

# Load Face Database
known_faces = load("face_database.joblib")

# Store recognized names
recognized_students = {}

# Output Folder
os.makedirs("output", exist_ok=True)

# Process Videos
for video in os.listdir("videos"):

    print(f"Processing {video}")

    capture = cv2.VideoCapture(
        f"videos/{video}"
    )

    width = int(
        capture.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        capture.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    fps = capture.get(
        cv2.CAP_PROP_FPS
    )

    if fps == 0:
        fps = 20

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    out = cv2.VideoWriter(
        f"output/{video}",
        fourcc,
        fps,
        (width, height)
    )

    # Tracking Data
    previous_center = {}
    movement_center = {}
    suspicious_student = set()

    movement_threshold = 150

    while True:

        ret, frame = capture.read()

        if not ret:
            print(
                f"Finished processing {video}"
            )
            break

        # Person + Phone Detection
        results = model.track(
            frame,
            persist=True,
            classes=[0, 67],
            verbose=False,
            tracker="bytetrack.yaml"
        )

        for result in results:

            boxes = result.boxes

            if boxes is None:
                continue

            # --------------------------
            # PHONE DETECTION
            # --------------------------
            for box in boxes:

                cls = int(box.cls[0])

                if cls == 67:

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0]
                    )

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 0, 255),
                        3
                    )

                    cv2.putText(
                        frame,
                        "PHONE DETECTED",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

            # --------------------------
            # TRACKED OBJECTS
            # --------------------------
            if boxes.id is None:
                continue

            for box, track_id, cls in zip(
                boxes.xyxy,
                boxes.id,
                boxes.cls
            ):

                cls = int(cls)

                # Only process persons
                if cls != 0:
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    box
                )

                track_id = int(track_id)

                # --------------------------
                # FACE RECOGNITION
                # --------------------------
                if (
                    track_id
                    not in recognized_students
                ):

                    try:

                        crop = frame[
                            max(0, y1):
                            max(y1 + 1, y2),

                            max(0, x1):
                            max(x1 + 1, x2)
                        ]

                        temp_file = (
                            f"temp_{track_id}.jpg"
                        )

                        cv2.imwrite(
                            temp_file,
                            crop
                        )

                        rep = DeepFace.represent(
                            img_path=temp_file,
                            model_name="Facenet",
                            enforce_detection=False
                        )

                        embedding = (
                            rep[0]["embedding"]
                        )

                        best_name = "Unknown"
                        best_score = -1

                        for (
                            person,
                            embeddings
                        ) in known_faces.items():

                            for known_embedding in embeddings:

                                score = (
                                    cosine_similarity(
                                        embedding,
                                        known_embedding
                                    )
                                )

                                if score > best_score:

                                    best_score = score
                                    best_name = person

                        if best_score > 0.60:

                            recognized_students[
                                track_id
                            ] = best_name

                        else:

                            recognized_students[
                                track_id
                            ] = "Unknown"

                    except Exception as e:

                        print(
                            f"Recognition Error: {e}"
                        )

                        recognized_students[
                            track_id
                        ] = "Unknown"

                # --------------------------
                # MOVEMENT ANALYSIS
                # --------------------------
                center_x = (
                    x1 + x2
                ) // 2

                center_y = (
                    y1 + y2
                ) // 2

                if (
                    track_id
                    not in previous_center
                ):

                    previous_center[
                        track_id
                    ] = (
                        center_x,
                        center_y
                    )

                    movement_center[
                        track_id
                    ] = 0

                prev_x, prev_y = (
                    previous_center[
                        track_id
                    ]
                )

                distance = (
                    (
                        center_x - prev_x
                    ) ** 2
                    +
                    (
                        center_y - prev_y
                    ) ** 2
                ) ** 0.5

                movement_center[
                    track_id
                ] += distance

                previous_center[
                    track_id
                ] = (
                    center_x,
                    center_y
                )

                if (
                    movement_center[
                        track_id
                    ]
                    >
                    movement_threshold
                ):

                    color = (
                        0,
                        0,
                        255
                    )

                    status = (
                        "SUSPICIOUS"
                    )

                    suspicious_student.add(
                        track_id
                    )

                else:

                    color = (
                        255,
                        0,
                        0
                    )

                    status = (
                        "NORMAL"
                    )

                name = (
                    recognized_students.get(
                        track_id,
                        "Unknown"
                    )
                )

                # --------------------------
                # DRAW RESULTS
                # --------------------------
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    f"{name} | ID {track_id}",
                    (x1, y1 - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Move {int(movement_center[track_id])} {status}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

        out.write(frame)

        cv2.imshow(
            "Detection",
            frame
        )

        if (
            cv2.waitKey(1)
            & 0xFF
            == ord("q")
        ):
            break

    print(
        f"Done with Processing of {video}"
    )

    capture.release()
    out.release()

cv2.destroyAllWindows()
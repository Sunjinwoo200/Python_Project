
import cv2
import face_recognition
import numpy as np
import csv
import os
import time

from pathlib import Path
from datetime import datetime

# ==========================================
# SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CAMERA_INDEX = 0
MATCH_TOLERANCE = 0.50
REQUIRED_FRAMES = 3

IMAGE_FILES = [
    ("shivam.jpg", "Shivam"),
    ("sung.jpg", "Sung")
]

# ==========================================
# LOAD REFERENCE FACES
# ==========================================

known_face_encodings = []
known_face_names = []

print("Loading reference images...")

for image_file, name in IMAGE_FILES:

    image_path = BASE_DIR / image_file

    if not image_path.exists():
        print("Image not found:", image_file)
        continue

    try:

        image = face_recognition.load_image_file(
            str(image_path)
        )

        locations = face_recognition.face_locations(
            image,
            number_of_times_to_upsample=2,
            model="hog"
        )

        encodings = face_recognition.face_encodings(
            image,
            locations
        )

        if encodings:

            known_face_encodings.append(encodings[0])
            known_face_names.append(name)

            print(name, "loaded successfully!")

        else:

            print("No face detected in:", image_file)

    except Exception as error:

        print("Image error:", error)


if len(known_face_encodings) == 0:
    print("WARNING: No valid reference images!")
    print("Camera will still open, but all faces will be Unknown.")


# ==========================================
# CREATE ATTENDANCE CSV
# ==========================================

current_date = datetime.now().strftime("%Y-%m-%d")

csv_file = BASE_DIR / (current_date + ".csv")

marked_students = set()

if csv_file.exists():

    with open(
        csv_file,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            if row.get("Name"):
                marked_students.add(row["Name"])


if not csv_file.exists() or csv_file.stat().st_size == 0:

    with open(
        csv_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Name",
            "Date",
            "Time"
        ])


print("\nAttendance CSV:", csv_file)


# ==========================================
# ATTENDANCE FUNCTION
# ==========================================

def mark_attendance(name):

    if name in marked_students:
        return

    now = datetime.now()

    date = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M:%S")

    try:

        with open(
            csv_file,
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                name,
                date,
                current_time
            ])

        marked_students.add(name)

        print("\nATTENDANCE SAVED SUCCESSFULLY!")
        print("Name:", name)
        print("Date:", date)
        print("Time:", current_time)
        print("CSV:", csv_file)

    except OSError as error:

        print("CSV ERROR:", error)


# ==========================================
# OPEN LAPTOP CAMERA
# ==========================================

def open_laptop_camera():

    # Try Windows DirectShow
    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    if camera.isOpened():
        success, frame = camera.read()

        if success and frame is not None:
            return camera

    camera.release()

    # Try Windows Media Foundation
    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_MSMF
    )

    if camera.isOpened():
        success, frame = camera.read()

        if success and frame is not None:
            return camera

    camera.release()

    # Try default backend
    camera = cv2.VideoCapture(CAMERA_INDEX)

    if camera.isOpened():
        success, frame = camera.read()

        if success and frame is not None:
            return camera

    camera.release()

    return None


camera = open_laptop_camera()

if camera is None:

    print("ERROR: Laptop camera could not open!")
    print("Check Windows camera permissions.")
    raise SystemExit


# Set camera resolution
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Create camera window
WINDOW_NAME = "FACE RECOGNITION ATTENDANCE"

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    WINDOW_NAME,
    1000,
    700
)

print("\nLaptop camera opened successfully!")
print("Show your face in front of the camera.")
print("Press Q to exit.")


# ==========================================
# RECOGNITION COUNTERS
# ==========================================

recognition_counts = {}

for name in known_face_names:
    recognition_counts[name] = 0

last_debug_time = 0


# ==========================================
# MAIN PROGRAM
# ==========================================

try:

    while True:

        success, frame = camera.read()

        if not success or frame is None:

            print("Camera frame error!")
            break

        # Mirror laptop camera
        frame = cv2.flip(frame, 1)

        height, width = frame.shape[:2]

        # Convert full camera image to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        rgb_frame = np.ascontiguousarray(rgb_frame)

        # ==================================
        # DETECT FACES
        # ==================================

        face_locations = face_recognition.face_locations(
            rgb_frame,
            number_of_times_to_upsample=2,
            model="hog"
        )

        face_encodings = face_recognition.face_encodings(
            rgb_frame,
            face_locations
        )

        if time.time() - last_debug_time > 2:

            print(
                "Faces detected:",
                len(face_locations)
            )

            last_debug_time = time.time()

        recognized_this_frame = set()

        # ==================================
        # RECOGNIZE FACES
        # ==================================

        for face_encoding, face_location in zip(
            face_encodings,
            face_locations
        ):

            name = "Unknown"
            best_distance = None

            if len(known_face_encodings) > 0:

                distances = face_recognition.face_distance(
                    known_face_encodings,
                    face_encoding
                )

                best_index = int(
                    np.argmin(distances)
                )

                best_distance = float(
                    distances[best_index]
                )

                if best_distance <= MATCH_TOLERANCE:

                    name = known_face_names[best_index]

                    recognized_this_frame.add(name)

                if name == "Unknown":

                    print(
                        "Unknown face. Closest distance:",
                        round(best_distance, 3)
                    )

            # ==================================
            # DRAW FACE RECTANGLE
            # ==================================

            top, right, bottom, left = face_location

            color = (
                (0, 255, 0)
                if name != "Unknown"
                else (0, 0, 255)
            )

            cv2.rectangle(
                frame,
                (left, top),
                (right, bottom),
                color,
                2
            )

            label_top = max(0, bottom - 35)

            cv2.rectangle(
                frame,
                (left, label_top),
                (right, bottom),
                color,
                cv2.FILLED
            )

            cv2.putText(
                frame,
                name,
                (left + 6, max(20, bottom - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

        # ==================================
        # CONFIRM RECOGNITION
        # ==================================

        for student in known_face_names:

            if student in recognized_this_frame:

                recognition_counts[student] += 1

                if (
                    recognition_counts[student] >= REQUIRED_FRAMES
                    and student not in marked_students
                ):

                    mark_attendance(student)

            else:

                recognition_counts[student] = 0

        # ==================================
        # CAMERA INFORMATION
        # ==================================

        cv2.putText(
            frame,
            "FACE RECOGNITION ATTENDANCE",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Faces Detected: " + str(len(face_locations)),
            (15, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Attendance: " + str(len(marked_students)),
            (15, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        if len(face_locations) == 0:

            cv2.putText(
                frame,
                "NO FACE DETECTED",
                (15, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        cv2.putText(
            frame,
            "Press Q to Exit",
            (15, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        # ==================================
        # SHOW LAPTOP CAMERA
        # ==================================

        cv2.imshow(
            WINDOW_NAME,
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break


finally:

    camera.release()

    cv2.destroyAllWindows()

    print("\nAttendance system closed.")

    print("Attendance CSV saved at:")
    print(csv_file)


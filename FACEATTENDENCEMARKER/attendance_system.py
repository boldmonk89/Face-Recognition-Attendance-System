import cv2
import face_recognition
import pandas as pd
from datetime import datetime
import os

KNOWN_FACES_DIR = "known_faces"
ATTENDANCE_FILE = "attendance.csv"

# Load known faces
known_face_encodings = []
known_face_names = []

for file in os.listdir(KNOWN_FACES_DIR):
    if file.endswith(('.jpg', '.png')):
        img = face_recognition.load_image_file(f"{KNOWN_FACES_DIR}/{file}")
        encodings = face_recognition.face_encodings(img)
        if len(encodings) > 0:
            known_face_encodings.append(encodings[0])
            known_face_names.append(os.path.splitext(file)[0])
        else:
            print(f"Warning: No face found in {file}")

# Prepare attendance CSV
if os.path.exists(ATTENDANCE_FILE):
    try:
        attendance_df = pd.read_csv(ATTENDANCE_FILE)
    except pd.errors.EmptyDataError:
        attendance_df = pd.DataFrame(columns=["Name", "Date", "Time"])
else:
    attendance_df = pd.DataFrame(columns=["Name", "Date", "Time"])

# Start webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot access camera")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    small_frame = cv2.resize(frame, (0,0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    for face_encoding, face_location in zip(face_encodings, face_locations):
        name = "Unknown"
        if len(known_face_encodings) > 0:
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            best_match_index = face_distances.argmin()
            if matches[best_match_index]:
                name = known_face_names[best_match_index]

                # Mark attendance only if not already today
                now = datetime.now()
                today = now.strftime("%Y-%m-%d")
                if not ((attendance_df['Name'] == name) & (attendance_df['Date'] == today)).any():
                    new_row = pd.DataFrame([{
                        "Name": name,
                        "Date": today,
                        "Time": now.strftime("%H:%M:%S")
                    }])
                    attendance_df = pd.concat([attendance_df, new_row], ignore_index=True)
                    attendance_df.to_csv(ATTENDANCE_FILE, index=False)
                    print(f"Attendance marked for {name} at {now.strftime('%H:%M:%S')}")

        # Draw rectangle + name
        top, right, bottom, left = [v*4 for v in face_location]
        cv2.rectangle(frame, (left, top), (right, bottom), (0,255,0), 2)
        cv2.putText(frame, name, (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Attendance System", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


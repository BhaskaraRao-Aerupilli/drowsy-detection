import cv2
import mediapipe as mp
import time
import pygame

# ================= AUDIO SETUP =================
pygame.mixer.init()

def start_alarm():
    if not pygame.mixer.music.get_busy():
        pygame.mixer.music.load("alarm.wav")
        pygame.mixer.music.play(-1)   # loop alarm

def stop_alarm():
    if pygame.mixer.music.get_busy():
        pygame.mixer.music.stop()

# ================= MEDIAPIPE SETUP =================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ================= CAMERA =================
cap = cv2.VideoCapture(0)

# ================= TIME THRESHOLDS =================
EYE_CLOSED_TIME_LIMIT = 2.0   # seconds
YAWN_TIME_LIMIT = 1.5         # seconds

# ================= STATE VARIABLES =================
eye_start_time = None
yawn_start_time = None
alarm_on = False

# ================= LANDMARK INDEXES =================
LEFT_EYE = [33, 160, 158, 133, 153, 144]
UPPER_LIP = 13
LOWER_LIP = 14

print("Driver Drowsiness Detection Started (ESC to exit)")

# ================= MAIN LOOP =================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    current_time = time.time()
    driver_alert = True   # assume alert unless proven otherwise

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            # -------- EYE CALCULATION --------
            eye_points = []
            for idx in LEFT_EYE:
                x = int(face_landmarks.landmark[idx].x * w)
                y = int(face_landmarks.landmark[idx].y * h)
                eye_points.append((x, y))

            eye_height = abs(eye_points[1][1] - eye_points[5][1])
            eye_width = abs(eye_points[0][0] - eye_points[3][0])
            eye_ratio = eye_height / eye_width if eye_width != 0 else 0

            # -------- MOUTH CALCULATION --------
            upper_lip_y = int(face_landmarks.landmark[UPPER_LIP].y * h)
            lower_lip_y = int(face_landmarks.landmark[LOWER_LIP].y * h)
            mouth_open = abs(lower_lip_y - upper_lip_y)

            # ================= EYE TIME LOGIC =================
            if eye_ratio < 0.25:
                driver_alert = False
                if eye_start_time is None:
                    eye_start_time = current_time

                eye_duration = current_time - eye_start_time
                cv2.putText(frame,
                            f"Eye Closed: {eye_duration:.2f}s",
                            (30, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 255), 2)

                if eye_duration >= EYE_CLOSED_TIME_LIMIT:
                    cv2.putText(frame,
                                "DROWSINESS ALERT!",
                                (30, 80),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0, 0, 255), 3)
                    start_alarm()
                    alarm_on = True
            else:
                eye_start_time = None

            # ================= YAWN TIME LOGIC =================
            if mouth_open > 25:
                driver_alert = False
                if yawn_start_time is None:
                    yawn_start_time = current_time

                yawn_duration = current_time - yawn_start_time
                cv2.putText(frame,
                            f"Yawning: {yawn_duration:.2f}s",
                            (30, 120),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (255, 255, 0), 2)

                if yawn_duration >= YAWN_TIME_LIMIT:
                    cv2.putText(frame,
                                "YAWNING ALERT!",
                                (30, 160),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0, 0, 255), 3)
                    start_alarm()
                    alarm_on = True
            else:
                yawn_start_time = None

    # ================= STOP ALARM IF DRIVER ALERT =================
    if driver_alert and alarm_on:
        stop_alarm()
        alarm_on = False

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

# ================= CLEANUP =================
cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()

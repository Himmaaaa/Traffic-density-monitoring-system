import cv2
import numpy as np

# ==============================
# Load Video
# ==============================

video_path = "traffic.mp4"   # Same folder
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error opening video file")
    exit()

# ==============================
# Background Subtractor
# ==============================

backSub = cv2.createBackgroundSubtractorMOG2(
    history=500,
    varThreshold=50,
    detectShadows=True
)

def classify_density(vehicle_count):
    if vehicle_count < 5:
        return "LOW"
    elif 5 <= vehicle_count < 15:
        return "MEDIUM"
    else:
        return "HIGH"

# ==============================
# Processing Loop (REAL-TIME)
# ==============================

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (800, 500))

    fgMask = backSub.apply(frame)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_OPEN, kernel)
    fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_CLOSE, kernel)

    _, fgMask = cv2.threshold(fgMask, 200, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(
        fgMask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    vehicle_count = 0

    for cnt in contours:
        if cv2.contourArea(cnt) > 800:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            vehicle_count += 1

    density = classify_density(vehicle_count)

    # Color logic
    if density == "LOW":
        color = (0,255,0)
    elif density == "MEDIUM":
        color = (0,255,255)
    else:
        color = (0,0,255)

    # Display info
    cv2.rectangle(frame, (10,10), (450,110), (0,0,0), -1)

    cv2.putText(frame, f"Vehicles: {vehicle_count}",
                (20,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.putText(frame, f"Traffic Density: {density}",
                (20,95), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    # LIVE WINDOW (Smooth)
    cv2.imshow("Traffic Density Monitoring", frame)

    if cv2.waitKey(30) & 0xFF == 27:   # Press ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
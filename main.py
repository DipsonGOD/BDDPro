import torch
import cv2
from ultralytics import YOLO

# -----------------------------
# Environment Information
# -----------------------------
print(f"Torch Version: {torch.__version__}")

if torch.cuda.is_available():
    print("Running on GPU")
else:
    print("Running on CPU")

# -----------------------------
# Load YOLO Model
# -----------------------------
model = YOLO("yolov8n.pt")

# COCO dataset bird class
BIRD_CLASS_ID = 14

# Confidence threshold
CONFIDENCE_THRESHOLD = 0.5

# -----------------------------
# Open Webcam
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# -----------------------------
# Main Loop
# -----------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame.")
        break

    # Run YOLO inference
    results = model(frame, verbose=False)

    detections = results[0]

    bird_count = 0

    # Process detections
    for box in detections.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        if class_id == BIRD_CLASS_ID and confidence >= CONFIDENCE_THRESHOLD:

            bird_count += 1

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Draw label
            label = f"Bird {confidence:.2f}"

            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # Display bird count
    cv2.putText(
        frame,
        f"Bird Count: {bird_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Show output
    cv2.imshow("BDDPro Bird Detection", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# -----------------------------
# Cleanup
# -----------------------------
cap.release()
cv2.destroyAllWindows()
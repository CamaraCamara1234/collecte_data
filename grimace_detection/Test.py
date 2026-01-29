import cv2
import time
from ultralytics import YOLO

# Configuration
# Chemin vers votre modèle YOLOv8
MODEL_PATH = "./grimace_runs/train/weights/best.pt"
CONFIDENCE = 0.6
CAMERA_SOURCE = 0  # 0 pour webcam, 1 pour USB, ou URL IP

# Initialisation
model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(CAMERA_SOURCE)

# Variables pour le calcul du FPS
prev_time = 0

# Couleurs personnalisées
COLORS = {
    "normal": (0, 255, 0),  # Vert
    "grimace": (0, 0, 255)   # Rouge
}

print("Démarrage de la détection... (Appuyez sur 'q' pour quitter)")

while True:
    success, img = cap.read()
    if not success:
        print("Erreur de lecture du flux vidéo")
        break

    # Calcul du FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time else 0
    prev_time = current_time

    # Détection YOLOv8
    results = model(img, conf=CONFIDENCE, verbose=False)[0]

    # Affichage des résultats
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]
        color = COLORS.get(cls_name, (255, 255, 0))

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{cls_name} {conf:.2f}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(img, (x1, y1 - h - 10), (x1 + w, y1), color, -1)
        cv2.putText(img, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # Affichage du FPS
    cv2.putText(img, f'FPS: {int(fps)}', (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Détection YOLOv8 en temps réel", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

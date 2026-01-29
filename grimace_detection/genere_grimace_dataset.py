import cv2
import os
from cvzone.FaceDetectionModule import FaceDetector
from datetime import datetime

# Initialisation
cap = cv2.VideoCapture(0)
detector = FaceDetector(minDetectionCon=0.75)
save_type = "normal"
img_id = 0
blur_threshold = 35

# Créer les dossiers
for t in ["normal", "grimace"]:
    os.makedirs(f'dataset/images/{t}', exist_ok=True)
    os.makedirs(f'dataset/labels/{t}', exist_ok=True)

def is_blurry(img, threshold=35):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return variance < threshold, variance

print("Appuie sur 's' pour sauvegarder une image, 'q' pour quitter.")

while True:
    success, img = cap.read()
    if not success:
        break

    blurry, blur_value = is_blurry(img, blur_threshold)
    blur_text = f"Blur: {blur_value:.2f} - {'BLURRY' if blurry else 'SHARP'}"

    img_with_box = img.copy()  # Pour affichage
    img_copy = img.copy()      # Pour sauvegarde

    # Détection des visages (sans dessin automatique)
    _, raw_bboxes = detector.findFaces(img_with_box, draw=False)

    # Dessiner les boîtes modifiées
    img_h, img_w = img_with_box.shape[:2]
    if raw_bboxes:
        for bbox in raw_bboxes:
            x, y, w, h = bbox["bbox"]

            # Padding personnalisé
            padding_x = int(w * 0.4)
            padding_y_top = int(h * 0.45)     # haut
            padding_y_bottom = int(h * 0.2) # bas

            # Nouvelles coordonnées avec padding
            x_new = max(0, x - padding_x)
            y_new = max(0, y - padding_y_top)
            w_new = min(img_w - x_new, w + 2 * padding_x)
            h_new = min(img_h - y_new, h + padding_y_top + padding_y_bottom)

            # Dessiner la boîte
            cv2.rectangle(img_with_box, (x_new, y_new), (x_new + w_new, y_new + h_new), (255, 0, 255), 2)

    # Infos affichées
    cv2.putText(img_with_box, f"Mode: {save_type.upper()} - Image ID: {img_id}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(img_with_box, blur_text, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 255), 2)

    cv2.imshow("Capture", img_with_box)
    key = cv2.waitKey(1)

    if key == ord('q'):
        break

    elif key == ord('n'):
        save_type = "normal"
        print("Mode changé : normal")

    elif key == ord('g'):
        save_type = "grimace"
        print("Mode changé : grimace")

    elif key == ord('s') and raw_bboxes and not blurry:
        img_name = f"{save_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        img_path = f"dataset/images/{save_type}/{img_name}"
        label_path = f"dataset/labels/{save_type}/{img_name.replace('.jpg', '.txt')}"

        # Sauvegarde de l'image sans box
        cv2.imwrite(img_path, img_copy)
        print(f"[INFO] Image SHARP sauvegardée : {img_path}")

        with open(label_path, 'w') as f:
            for bbox in raw_bboxes:
                x, y, w, h = bbox["bbox"]

                # Même padding que pour l'affichage
                padding_x = int(w * 0.4)
                padding_y_top = int(h * 0.45)
                padding_y_bottom = int(h * 0.2)

                x = max(0, x - padding_x)
                y = max(0, y - padding_y_top)
                w = min(img_w - x, w + 2 * padding_x)
                h = min(img_h - y, h + padding_y_top + padding_y_bottom)

                # Normalisation pour YOLO format
                cx = (x + w / 2) / img_w
                cy = (y + h / 2) / img_h
                nw = w / img_w
                nh = h / img_h
                class_id = 0 if save_type == "normal" else 1
                f.write(f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

        img_id += 1

    elif key == ord('s') and blurry:
        print(f"[WARNING] Image floue ignorée (blur = {blur_value:.2f})")

cap.release()
cv2.destroyAllWindows()
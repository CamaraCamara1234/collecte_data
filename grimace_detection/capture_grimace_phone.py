import cv2
import os
from cvzone.FaceDetectionModule import FaceDetector
from datetime import datetime

# Initialisation
url = "http://192.168.11.101:8080/video"
cap = cv2.VideoCapture(url)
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

print("Appuie sur 's' pour sauvegarder, 'n' pour mode normal, 'g' pour grimace, 'q' pour quitter.")

while True:
    success, img = cap.read()
    if not success:
        print("Erreur de lecture du flux. Vérifiez l'URL ou la connexion.")
        break

    blurry, blur_value = is_blurry(img, blur_threshold)
    blur_text = f"Blur: {blur_value:.2f} - {'BLURRY' if blurry else 'SHARP'}"

    # Détection visage sans dessin initial
    img_copy = img.copy()
    _, raw_bboxes = detector.findFaces(img_copy, draw=False)
    
    # Création de l'image avec boîte personnalisée
    img_with_box = img.copy()
    
    if raw_bboxes:
        for bbox in raw_bboxes:
            x, y, w, h = bbox["bbox"]
            
            # Ajustement du padding
            padding_x = int(w * 0.2)  # 30% sur les côtés
            padding_y_top = int(h * 0.5)  # 60% en haut
            padding_y_bottom = int(h * 0.2)  # 40% en bas
            
            x = max(0, x - padding_x)
            y = max(0, y - padding_y_top)
            w = min(img.shape[1] - x, w + 2 * padding_x)
            h = min(img.shape[0] - y, h + padding_y_top + padding_y_bottom)
            
            # Dessin de la boîte personnalisée
            cv2.rectangle(img_with_box, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Affichage des infos
    cv2.putText(img_with_box, f"Mode: {save_type.upper()} - Image ID: {img_id}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(img_with_box, blur_text, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 255), 2)

    cv2.imshow("Capture (Mobile Camera)", img_with_box)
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

        # Sauvegarde avec la région agrandie
        expanded_face = img_copy[y:y+h, x:x+w] if raw_bboxes else img_copy
        cv2.imwrite(img_path, expanded_face)
        print(f"[INFO] Image sauvegardée : {img_path}")

        with open(label_path, 'w') as f:
            if raw_bboxes:
                cx = (x + w / 2) / img.shape[1]
                cy = (y + h / 2) / img.shape[0]
                nw = w / img.shape[1]
                nh = h / img.shape[0]
                class_id = 0 if save_type == "normal" else 1
                f.write(f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

        img_id += 1
    elif key == ord('s') and blurry:
        print(f"[WARNING] Image floue ignorée (blur = {blur_value:.2f})")

cap.release()
cv2.destroyAllWindows()
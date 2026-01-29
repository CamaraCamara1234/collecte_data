import cv2
import os
from cvzone.FaceDetectionModule import FaceDetector
from datetime import datetime

# Initialisation
# url = "http://192.168.0.87:8080/video"
cap = cv2.VideoCapture(0)
detector = FaceDetector(minDetectionCon=0.75)
save_type = "normal"
img_id = 0
blur_threshold = 35

# Dossiers
for split in ["train"]:
    for folder in ["images", "labels"]:
        for t in ["normal", "grimace"]:
            os.makedirs(f'dataset/{folder}/{split}/{t}', exist_ok=True)


def is_blurry(img, threshold=35):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return variance < threshold, variance


print("Appuie sur 's' pour sauvegarder, 'n' pour normal, 'g' pour grimace, 'q' pour quitter.")

while True:
    success, img = cap.read()
    if not success:
        print("Erreur de lecture du flux.")
        break

    blurry, blur_value = is_blurry(img, blur_threshold)
    blur_text = f"Blur: {blur_value:.2f} - {'FLUE' if blurry else 'NETTE'}"

    img_copy = img.copy()
    _, raw_bboxes = detector.findFaces(img_copy, draw=False)

    img_with_box = img.copy()
    if raw_bboxes:
        for bbox in raw_bboxes:
            x, y, w, h = bbox["bbox"]

            # Appliquer padding vers le haut et le bas
            padding_x = int(w * 0.1)
            padding_y_top = int(h * 0.5)
            padding_y_bottom = int(h * 0.15)

            x_pad = max(0, x - padding_x)
            y_pad = max(0, y - padding_y_top)
            w_pad = min(img.shape[1] - x_pad, w + 2 * padding_x)
            h_pad = min(img.shape[0] - y_pad, h +
                        padding_y_top + padding_y_bottom)

            cv2.rectangle(img_with_box, (x_pad, y_pad),
                          (x_pad + w_pad, y_pad + h_pad), (0, 255, 0), 2)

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
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        img_name = f"{save_type}_{timestamp}.jpg"
        img_path = f"dataset/images/train/{save_type}/{img_name}"
        label_path = f"dataset/labels/train/{save_type}/{img_name.replace('.jpg', '.txt')}"

        cv2.imwrite(img_path, img)

        with open(label_path, 'w') as f:
            for bbox in raw_bboxes:
                x, y, w, h = bbox["bbox"]

                # Padding
                padding_x = int(w * 0.1)
                padding_y_top = int(h * 0.5)
                padding_y_bottom = int(h * 0.15)

                x_pad = max(0, x - padding_x)
                y_pad = max(0, y - padding_y_top)
                w_pad = min(img.shape[1] - x_pad, w + 2 * padding_x)
                h_pad = min(img.shape[0] - y_pad, h +
                            padding_y_top + padding_y_bottom)

                cx = (x_pad + w_pad / 2) / img.shape[1]
                cy = (y_pad + h_pad / 2) / img.shape[0]
                nw = w_pad / img.shape[1]
                nh = h_pad / img.shape[0]
                class_id = 0 if save_type == "normal" else 1
                f.write(f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

        print(f"[INFO] Image sauvegardée : {img_path}")
        img_id += 1
    elif key == ord('s') and blurry:
        print(f"[WARNING] Image floue ignorée (blur = {blur_value:.2f})")

cap.release()
cv2.destroyAllWindows()

import cv2
import time
from deepface import DeepFace
import numpy as np

# Configuration
CAMERA_SOURCE = 0  # Webcam par défaut
EMOTIONS_TO_ACCEPT = ['happy', 'neutral']
MIN_FACE_CONFIDENCE = 0.85  # Seuil de confiance minimum pour un visage
MIN_FACE_SIZE = 100  # Taille minimale du visage en pixels

print("Initialisation de la caméra...")

# Initialisation vidéo
cap = cv2.VideoCapture(CAMERA_SOURCE)
if not cap.isOpened():
    print("Erreur: Caméra non disponible")
    exit()

# Configuration DeepFace
deepface_params = {
    'actions': ['emotion'],
    'detector_backend': 'retinaface',  # Détection précise
    'enforce_detection': False,
    'silent': True
}

def analyze_frame(frame):
    """Analyse une image capturée et retourne les résultats"""
    try:
        analyses = DeepFace.analyze(img_path=frame, **deepface_params)
        return analyses
    except Exception as e:
        print(f"Erreur d'analyse: {e}")
        return []

def draw_results(frame, analyses):
    """Dessine les résultats sur l'image"""
    for analysis in analyses:
        try:
            # Coordonnées du visage
            x, y, w, h = analysis['region']['x'], analysis['region']['y'], analysis['region']['w'], analysis['region']['h']
            
            # Vérification taille et confiance
            if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
                continue
            if analysis['face_confidence'] < MIN_FACE_CONFIDENCE:
                continue
                
            # Emotion détectée
            emotion = analysis['dominant_emotion']
            confidence = analysis['emotion'][emotion]
            
            # Couleur et label
            color = (0, 255, 0) if emotion in EMOTIONS_TO_ACCEPT else (0, 0, 255)
            label = f"{emotion} ({confidence:.1f}%)"
            
            # Dessin
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
        except Exception as e:
            print(f"Erreur dessin: {e}")
            continue
            
    return frame

print("Mode capture manuelle activé")
print("Appuyez sur ESPACE pour capturer une photo")
print("Appuyez sur 'q' pour quitter")

captured_frame = None
analysis_results = []

while True:
    # Lecture du flux vidéo
    ret, frame = cap.read()
    if not ret:
        continue
    
    # Affichage du flux ou du résultat
    if captured_frame is None:
        display_frame = frame.copy()
        cv2.putText(display_frame, "Appuyez sur ESPACE pour capturer", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    else:
        display_frame = draw_results(captured_frame.copy(), analysis_results)
        cv2.putText(display_frame, "Appuyez sur ESPACE pour une nouvelle capture", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    cv2.imshow("Detection d'Emotions", display_frame)
    
    # Gestion des touches
    key = cv2.waitKey(1)
    
    if key == ord(' '):  # ESPACE pour capturer
        captured_frame = frame.copy()
        print("Analyse en cours...")
        analysis_results = analyze_frame(captured_frame)
        print("Analyse terminée!")
        
    elif key == ord('q'):  # 'q' pour quitter
        break

cap.release()
cv2.destroyAllWindows()
print("Programme terminé")
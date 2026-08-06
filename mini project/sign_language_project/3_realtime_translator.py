import pickle
import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector

# Load trained model
with open('./model.p', 'rb') as f:
    model_dict = pickle.load(f)
model = model_dict['model']

detector = HandDetector(maxHands=2, detectionCon=0.7)

cap = cv2.VideoCapture(0)

WINDOW_NAME = 'Sign Language Translator'
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
is_fullscreen = False

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    
    # Detect hands
    hands, frame = detector.findHands(frame, draw=True)

    if hands:
        # Loop through EVERY detected hand so both get predicted!
        for hand in hands:
            lmList = hand['lmList']
            data_aux = []
            x_ = [lm[0] for lm in lmList]
            y_ = [lm[1] for lm in lmList]

            for lm in lmList:
                data_aux.append(lm[0] - min(x_))
                data_aux.append(lm[1] - min(y_))

            # Predict sign for THIS specific hand
            prediction = model.predict([np.asarray(data_aux)])
            predicted_character = prediction[0]

            # Bounding Box & Text for THIS hand
            x, y, w, h = hand['bbox']
            text = f"{predicted_character.upper()}"
            
            cv2.rectangle(frame, (x - 10, y - 50), (x + w + 10, y - 10), (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, text, (x, y - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.rectangle(frame, (x - 10, y - 10), (x + w + 10, y + h + 10), (0, 255, 0), 2)

    cv2.putText(frame, "[F] Fullscreen | [Q] Quit", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.imshow(WINDOW_NAME, frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('f') or key == ord('F'):
        is_fullscreen = not is_fullscreen
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, 
                               cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL)

    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()
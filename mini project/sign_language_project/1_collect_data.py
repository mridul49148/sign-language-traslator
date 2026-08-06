import os
import pickle
import cv2
from cvzone.HandTrackingModule import HandDetector

detector = HandDetector(maxHands=2, detectionCon=0.7)

classes = ['hello', 'thank_you', 'i_love_you', 'yes', 'no']
dataset_size = 100

cap = cv2.VideoCapture(0)

data = []
labels = []

for j, target_class in enumerate(classes):
    print(f'Collecting data for class: {target_class}')

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        
        cv2.putText(frame, f'Ready for "{target_class}"? Press "Q" to start!', (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow('Data Collector', frame)
        
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    counter = 0
    while counter < dataset_size:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        
        hands, frame = detector.findHands(frame, draw=True)

        if hands:
            # Save EACH detected hand as an independent 42-feature sample!
            for hand in hands:
                lmList = hand['lmList']
                data_aux = []
                x_ = [lm[0] for lm in lmList]
                y_ = [lm[1] for lm in lmList]

                for lm in lmList:
                    data_aux.append(lm[0] - min(x_))
                    data_aux.append(lm[1] - min(y_))

                data.append(data_aux)
                labels.append(target_class)
                counter += 1

        cv2.putText(frame, f'Capturing "{target_class}": {counter}/{dataset_size}', (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow('Data Collector', frame)
        cv2.waitKey(25)

cap.release()
cv2.destroyAllWindows()

with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

print("\nData collection complete! Data saved to 'data.pickle'.")
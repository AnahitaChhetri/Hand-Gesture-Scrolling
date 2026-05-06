import cv2

import mediapipe as medpipe
import pyautogui
#camera accessing, hand tracking, and automatic scrolling
med_pipe_hands=medpipe.solutions.hands
med_pipe_drawing=medpipe.solutions.drawing_utils
#can now draw the lines and circles
hands=med_pipe_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
#max number of hands it can track is 1, confidence for detecting hands in minimum 70%
capture_vid = cv2.VideoCapture(0)
#starting camera
def hand_open(hand_landmarks):
    #tracking whether the fingers are open or not!
    fingers = []
    finger_tips=[4,8,12,16,20]

    if hand_landmarks.landmark[finger_tips[0]].x > hand_landmarks.landmark[finger_tips[0]-1].x:
        fingers.append(1)
    else:
        fingers.append(0)
    
    for id in range(1,5):
        if hand_landmarks.landmark[finger_tips[id]].y < hand_landmarks.landmark[finger_tips[id]-2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers

while True:
    ret,frame=capture_vid.read()
    if not ret:
        print("Error opening webcam!")
        break
    frame=cv2.flip(frame,1)

    rgb_cam=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_cam)
    #
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            med_pipe_drawing.draw_landmarks(frame, hand_landmarks, med_pipe_hands.HAND_CONNECTIONS) 
            finger_state=hand_open(hand_landmarks)
            total=sum(finger_state)

            if total==5:
                cv2.putText(frame, "Hand-Gesture Controlled Scrolling- Open Hand(UP)", (10,50), cv2.FONT_HERSHEY_SIMPLEX,1, (0,0, 255,), 2)
                pyautogui.scroll(300)

            elif total==0:
                cv2.putText(frame, "Hand-Gesture Controlled Scrolling- Closed Fist(DOWN)", (10,50), cv2.FONT_HERSHEY_SIMPLEX,1, (0,0, 255,), 2)
                pyautogui.scroll(-300)

    cv2.imshow("Hand Gesture Controlled Scrolling:", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

capture_vid.release()
cv2.destroyAllWindows()


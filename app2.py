
import cv2
import mediapipe as mp
import pygame
import time


# Initialize Pygame mixer
pygame.mixer.init()


# Load sounds
sound_files = {
    "clap": "sounds/clap.wav",
    "kick": "sounds/kick.wav",
    "drum": "sounds/drum.wav",
    "drum2": "sounds/drum2.wav",
    "guitar": "sounds/guitar.wav",
    "guitar2": "sounds/guitar2.wav",
    "teuuuu": "sounds/teuuuu.wav",
    "weee": "sounds/weee.wav"
}
sounds = {name: pygame.mixer.Sound(file) for name, file in sound_files.items()}


# MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils


# Cooldown
gesture_cooldown = 0.5
last_trigger_time = 0


# Finger state helper
def fingers_up(landmarks):
    tips_ids = [4, 8, 12, 16, 20]
    fingers = []
    # Thumb
    fingers.append(landmarks[4].x < landmarks[3].x)  # True if thumb is open (Right hand)
    # Other fingers
    for id in range(1,5):
        fingers.append(landmarks[tips_ids[id]].y < landmarks[tips_ids[id]-2].y)
    return fingers  # [thumb, index, middle, ring, pinky]


# Detect gesture
def detect_gesture(landmarks, handedness):
    finger_state = fingers_up(landmarks)  # [thumb, index, middle, ring, pinky]


    # Right / Left
    hand = handedness


    # 1. First Finger (index up)
    if finger_state[1] and not finger_state[2] and not finger_state[3] and not finger_state[4]:
        return "drum" if hand=="Right" else "drum2"


    # 2. OK Sign (thumb touches index)
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    if abs(thumb_tip.x - index_tip.x) < 0.05 and abs(thumb_tip.y - index_tip.y) < 0.05:
        return "guitar" if hand=="Right" else "guitar2"


    # 3. V Sign (index + middle)
    if finger_state[1] and finger_state[2] and not finger_state[3] and not finger_state[4]:
        return "teuuuu" if hand=="Right" else "weee"


    # 4. Palm (all fingers up except thumb optional)
    if all(finger_state[1:]):  # index, middle, ring, pinky
        return "clap" if hand=="Right" else "kick"


    return None


# Webcam
cap = cv2.VideoCapture(0)


while True:
    ret, frame = cap.read()
    if not ret:
        break


    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)


    gesture = None
    if result.multi_hand_landmarks and result.multi_handedness:
        for hand_landmarks, hand_handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            hand_label = hand_handedness.classification[0].label  # Right / Left
            gesture = detect_gesture(hand_landmarks.landmark, hand_label)


    current_time = time.time()
    if gesture and (current_time - last_trigger_time) > gesture_cooldown:
        print(f"Detected gesture: {gesture}")
        sounds[gesture].play()
        last_trigger_time = current_time


    cv2.putText(frame, f'Gesture: {gesture}' if gesture else '', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Gesture Music AI", frame)


    if cv2.waitKey(1) & 0xFF == 27:
        break


cap.release()
cv2.destroyAllWindows()

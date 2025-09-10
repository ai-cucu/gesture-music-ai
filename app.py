import cv2
import mediapipe as mp
import pygame
import time
import random
from collections import deque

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
    "weee": "sounds/weee.wav",
    # AI accompaniment samples (add your own)
    "bass": "sounds/bass.wav",
    "synth": "sounds/synth.wav",
    "extra_drum": "sounds/extradrum.wav"
}
sounds = {name: pygame.mixer.Sound(file) for name, file in sound_files.items()}

# MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Gesture cooldown
gesture_cooldown = 0.5
last_trigger_time = 0

# Gesture history for AI Remix Mode
gesture_history = deque(maxlen=4)

# Visual effects list
effects = []

# Finger state helper
def fingers_up(landmarks):
    tips_ids = [4, 8, 12, 16, 20]
    fingers = []
    # Thumb
    fingers.append(landmarks[4].x < landmarks[3].x)
    # Other fingers
    for id in range(1,5):
        fingers.append(landmarks[tips_ids[id]].y < landmarks[tips_ids[id]-2].y)
    return fingers

# Detect gesture
def detect_gesture(landmarks, handedness):
    finger_state = fingers_up(landmarks)
    hand = handedness

    if finger_state[1] and not finger_state[2] and not finger_state[3] and not finger_state[4]:
        return "drum" if hand=="Right" else "drum2"

    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    if abs(thumb_tip.x - index_tip.x) < 0.05 and abs(thumb_tip.y - index_tip.y) < 0.05:
        return "guitar" if hand=="Right" else "guitar2"

    if finger_state[1] and finger_state[2] and not finger_state[3] and not finger_state[4]:
        return "teuuuu" if hand=="Right" else "weee"

    if all(finger_state[1:]):
        return "clap" if hand=="Right" else "kick"

    return None

# Simple AI Remix function
def ai_remix():
    if not gesture_history:
        return

    last_gesture = gesture_history[-1]
    accompaniments = []
    color = (0, 255, 0)

    if last_gesture in ["drum", "drum2", "clap", "kick"]:
        accompaniments.append("bass")
        color = (255, 0, 0)
    if last_gesture in ["guitar", "guitar2", "teuuuu", "weee"]:
        accompaniments.append("synth")
        color = (0, 0, 255)
    if random.random() < 0.3:
        accompaniments.append("extra_drum")
        color = (0, 255, 255)

    for sound in accompaniments:
        sounds[sound].play()

    # Add visual effect
    effects.append({"pos": (random.randint(50, 590), random.randint(50, 430)), 
                    "radius": 30, "color": color, "life": 15})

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
            hand_label = hand_handedness.classification[0].label
            gesture = detect_gesture(hand_landmarks.landmark, hand_label)

    current_time = time.time()
    if gesture and (current_time - last_trigger_time) > gesture_cooldown:
        print(f"Detected gesture: {gesture}")
        sounds[gesture].play()
        last_trigger_time = current_time
        gesture_history.append(gesture)
        ai_remix()

    # Draw visual effects
    new_effects = []
    for e in effects:
        cv2.circle(frame, e["pos"], e["radius"], e["color"], 3)
        e["radius"] += 5  # grow
        e["life"] -= 1
        if e["life"] > 0:
            new_effects.append(e)
    effects = new_effects

    cv2.putText(frame, f'Gesture: {gesture}' if gesture else '', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Gesture Music AI + AI Remix + Visuals", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

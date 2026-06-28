import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

WIDTH = 1280
HEIGHT = 720

canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

prev_x = None
prev_y = None

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (WIDTH, HEIGHT))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    screen = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                screen,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            tip = hand_landmarks.landmark[8]

            x = int(tip.x * WIDTH)
            y = int(tip.y * HEIGHT)

            cv2.circle(screen, (x, y), 10, (0, 255, 0), -1)

            if prev_x is not None and prev_y is not None:
                cv2.line(
                    canvas,
                    (prev_x, prev_y),
                    (x, y),
                    (255, 255, 255),
                    5
                )

            prev_x = x
            prev_y = y

    else:
        prev_x = None
        prev_y = None

    result = cv2.add(screen, canvas)

    cv2.putText(
        result,
        "C = Clear | ESC = Exit",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Air Drawing", result)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("c"):
        canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
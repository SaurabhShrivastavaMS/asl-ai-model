import cv2
import time
import os
import torch
import numpy as np
import mediapipe as mp

from src.models.lstm_model import ASLLSTM


# -----------------------------
# CONFIG
# -----------------------------
SEQUENCE_LENGTH = 30

MODEL_PATH = os.path.join(
    "models",
    "lstm_v1.pth"
)

MOTION_THRESHOLD = 0.03

COOLDOWN = 2


LABEL_MAP = {
    0: "HELLO",
    1: "THANKYOU",
    2: "YES",
    3: "NO",
    4: "HELP",
    5: "BACKGROUND"
}


# -----------------------------
# LOAD MODEL
# -----------------------------
device = torch.device(
    "cpu"
)

model = ASLLSTM(
    input_size=189,
    hidden_size=128,
    num_layers=2,
    num_classes=6
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.eval()

print(
    "Model loaded."
)


# -----------------------------
# MEDIAPIPE
# -----------------------------
mp_hands = mp.solutions.hands

mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# -----------------------------
# FEATURE EXTRACTION
# -----------------------------
def extract_keypoints(
    results,
    prev_landmarks
):

    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        landmarks = np.array(
            [
                [lm.x,lm.y,lm.z]
                for lm in hand.landmark
            ]
        )

        raw = landmarks.flatten()

        wrist = landmarks[0]

        relative = (
            landmarks - wrist
        ).flatten()


        if prev_landmarks is None:

            velocity = np.zeros_like(
                landmarks
            ).flatten()

        else:

            velocity = (
                landmarks
                - prev_landmarks
            ).flatten()


        features = np.concatenate(
            [
                raw,
                relative,
                velocity
            ]
        )

        return (
            features,
            landmarks
        )

    else:

        return (
            np.zeros(189),
            prev_landmarks
        )


# -----------------------------
# MOTION DETECTOR
# -----------------------------
def motion_detected(
    current,
    previous
):

    if (
        previous is None
    ):
        return False


    motion = np.linalg.norm(
        current - previous
    )

    return (
        motion
        > MOTION_THRESHOLD
    )


# -----------------------------
# CAMERA
# -----------------------------
cap = cv2.VideoCapture(0)

prev_landmarks = None

prediction_text = (
    "Waiting..."
)


# -----------------------------
# MAIN LOOP
# -----------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        break


    image = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(
        image
    )


    features, current_landmarks = (
        extract_keypoints(
            results,
            prev_landmarks
        )
    )


    # Draw landmarks
    if results.multi_hand_landmarks:

        for hand_landmarks in (
            results.multi_hand_landmarks
        ):

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )


    # -------------------------
    # WAIT FOR SIGN START
    # -------------------------
    if motion_detected(
        current_landmarks,
        prev_landmarks
    ):

        print(
            "Motion detected."
        )

        sequence = []

        capture_prev = (
            prev_landmarks
        )


        # ---------------------
        # CAPTURE 30 FRAMES
        # ---------------------
        for i in range(
            SEQUENCE_LENGTH
        ):

            ret, frame = cap.read()

            if not ret:
                break


            image = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = hands.process(
                image
            )


            feat, capture_prev = (
                extract_keypoints(
                    results,
                    capture_prev
                )
            )

            sequence.append(
                feat
            )


            cv2.putText(
                frame,
                f"Recording {i+1}/30",
                (10,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2
            )

            cv2.imshow(
                "ASL Realtime",
                frame
            )

            cv2.waitKey(1)


        # ---------------------
        # RUN MODEL
        # ---------------------
        if len(sequence) == 30:

            x = torch.tensor(
                np.array(
                    sequence
                ),
                dtype=torch.float32
            )

            x = x.unsqueeze(0)


            with torch.no_grad():

                logits = model(x)

                probs = torch.softmax(
                    logits,
                    dim=1
                )

                conf, pred = torch.max(
                    probs,
                    1
                )

                prediction_text = (
                    LABEL_MAP[
                        pred.item()
                    ]
                )


                print(
                    "Prediction:",
                    prediction_text,
                    "Conf:",
                    conf.item()
                )


        # ---------------------
        # COOLDOWN
        # ---------------------
        time.sleep(
            COOLDOWN
        )


    # -------------------------
    # UPDATE PREV
    # -------------------------
    prev_landmarks = (
        current_landmarks
    )


    # -------------------------
    # DISPLAY
    # -------------------------
    cv2.putText(
        frame,
        f"Prediction: {prediction_text}",
        (10,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,0,0),
        2
    )


    cv2.imshow(
        "ASL Realtime",
        frame
    )


    if (
        cv2.waitKey(1)
        & 0xFF
        == ord("q")
    ):
        break


cap.release()

cv2.destroyAllWindows()
import os
import cv2
import numpy as np
import mediapipe as mp

from datetime import datetime


# ==============================
# DEFAULT CONFIG
# ==============================
DATA_PATH = "data/processed"

DEFAULT_ACTIONS = [
    "HELLO",
    "THANKYOU",
    "YES",
    "NO",
    "HELP",
    "BACKGROUND"
]


# ==============================
# USER INPUT
# ==============================
print("\n=== ASL DATA COLLECTION ===")

mode = input(
    "Select mode:\n"
    "1. Record all actions\n"
    "2. Record specific action\n"
    "3. Add new action\n"
    "Enter choice (1/2/3): "
)


if mode == "1":
    actions = DEFAULT_ACTIONS

elif mode == "2":

    print("Available actions:", DEFAULT_ACTIONS)

    action = input(
        "Enter action to record: "
    ).upper()

    actions = [action]


elif mode == "3":

    action = input(
        "Enter new action name: "
    ).upper()

    actions = [action]

    DEFAULT_ACTIONS.append(
        action
    )

else:

    print(
        "Invalid choice. "
        "Defaulting to all actions."
    )

    actions = DEFAULT_ACTIONS


SEQUENCE_LENGTH = int(
    input(
        "Enter sequence length "
        "(default 30): "
    ) or 30
)

NUM_SAMPLES = int(
    input(
        "Enter number of samples "
        "per action (default 30): "
    ) or 30
)


# Reject sample if too many zero frames
MAX_ZERO_FRAMES = 2


# ==============================
# INIT MEDIAPIPE
# ==============================
mp_hands = mp.solutions.hands

mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ==============================
# CREATE FOLDERS
# ==============================
for action in actions:

    os.makedirs(
        os.path.join(
            DATA_PATH,
            action
        ),
        exist_ok=True
    )


# ==============================
# EXTRACT KEYPOINTS
# ==============================
def extract_keypoints(results, prev_landmarks=None):

    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        landmarks = np.array(
            [
                [lm.x, lm.y, lm.z]
                for lm in hand.landmark
            ]
        )

        # Wrist anchor
        wrist = landmarks[0]

        # Return raw or relative coordinates
        raw = landmarks.flatten()

        # Relative coordinates
        relative = (landmarks - wrist).flatten()

        # --------------------
        # Velocity
        # --------------------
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
            [raw, relative, velocity]
        )

        return ( features, landmarks )

    else:
        return ( np.zeros(189), prev_landmarks )


# ==============================
# AUTO-ADJUST FRAME
# ==============================
def auto_adjust(
    frame,
    target_mean=120,
    target_std=50
):

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    mean = np.mean(gray)

    std = np.std(gray)

    if std < 1:
        std = 1


    alpha = target_std / std

    beta = target_mean - alpha * mean


    adjusted = cv2.convertScaleAbs(
        frame,
        alpha=alpha,
        beta=beta
    )

    return adjusted


# ==============================
# TRIM IDLE FRAMES
# ==============================
def trim_idle_frames(
    sequence,
    motion_threshold=0.02
):

    seq = np.array(sequence)

    # Motion between frames
    diffs = np.linalg.norm(
        np.diff(seq, axis=0),
        axis=1
    )

    active_frames = np.where(
        diffs > motion_threshold
    )[0]


    if len(active_frames) == 0:
        return seq


    start = active_frames[0]

    end = active_frames[-1] + 1


    trimmed = seq[start:end]

    return trimmed


# ==============================
# PAD OR RESAMPLE SEQUENCE
# ==============================
def pad_or_resample(
    seq,
    target_len=30
):

    n = len(seq)

    if n == target_len:
        return seq


    if n > target_len:

        idx = np.linspace(
            0,
            n-1,
            target_len
        ).astype(int)

        return seq[idx]


    # If too short, repeat last frame
    pad_count = (
        target_len - n
    )

    pads = np.repeat(
        seq[-1:],
        pad_count,
        axis=0
    )

    return np.vstack(
        [seq, pads]
    )



# ==============================
# START CAPTURE
# ==============================
cap = cv2.VideoCapture(0)


# Try manual exposure
cap.set(
    cv2.CAP_PROP_AUTO_EXPOSURE,
    0.25
)

cap.set(
    cv2.CAP_PROP_EXPOSURE,
    -7
)


# ==============================
# RECORD
# ==============================
for action in actions:

    print(
        f"\nCollecting data for: {action}"
    )

    sample_count = 0


    while sample_count < NUM_SAMPLES:

        sequence = []


        print(
            f"Sample "
            f"{sample_count+1}/{NUM_SAMPLES} "
            f"- Press SPACE to start"
        )


        # ----------------------
        # WAIT FOR SPACE
        # ----------------------
        while True:

            ret, frame = cap.read()

            cv2.putText(
                frame,
                f"{action} | "
                f"Press SPACE",
                (10,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2
            )

            cv2.imshow(
                "Collect Data",
                frame
            )

            if (
                cv2.waitKey(1)
                & 0xFF
                == ord(" ")
            ):
                break


        # ----------------------
        # COUNTDOWN
        # ----------------------
        for count in [3,2,1]:

            ret, frame = cap.read()

            cv2.putText(
                frame,
                f"Starting in {count}",
                (100,200),
                cv2.FONT_HERSHEY_SIMPLEX,
                2,
                (0,255,0),
                4
            )

            cv2.imshow(
                "Collect Data",
                frame
            )

            cv2.waitKey(1000)


        # ----------------------
        # CAPTURE SEQUENCE
        # ----------------------
        prev_landmarks = None

        for frame_num in range(
            SEQUENCE_LENGTH
        ):

            ret, frame = cap.read()

            frame = auto_adjust(
                frame
            )

            image = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = hands.process(
                image
            )

            keypoints, prev_landmarks = extract_keypoints(
                results,
                prev_landmarks
            )

            sequence.append(
                keypoints
            )


            # Draw landmarks
            if results.multi_hand_landmarks:

                for hand_landmarks in (
                    results.multi_hand_landmarks
                ):

                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )


            cv2.putText(
                frame,
                f"{action} "
                f"{frame_num+1}/"
                f"{SEQUENCE_LENGTH}",
                (10,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255,0,0),
                2
            )

            cv2.imshow(
                "Collect Data",
                frame
            )

            cv2.waitKey(1)


        # ----------------------
        # QUALITY CHECK
        # ----------------------
        sequence_array = trim_idle_frames(
            sequence
        )

        sequence_array = pad_or_resample(
            sequence_array
        )

        zero_frames = np.sum(
            np.all(
                sequence_array == 0,
                axis=1
            )
        )


        if (
            zero_frames
            > MAX_ZERO_FRAMES
        ):

            print(
                f"Rejected sample "
                f"(tracking loss: "
                f"{zero_frames} "
                f"zero frames)"
            )

            # DO NOT increment count
            continue


        # ----------------------
        # SAVE SAMPLE
        # ----------------------
        file_name = os.path.join(
            DATA_PATH,
            action,
            f"{action}_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.npy"
        )


        np.save(
            file_name,
            sequence_array
        )


        print(
            f"Saved: {file_name} "
            f"(zero_frames={zero_frames})"
        )


        sample_count += 1


print(
    "\nData collection complete!"
)


cap.release()

cv2.destroyAllWindows()
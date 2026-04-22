import os
import shutil
import numpy as np

DATA_DIR = "data/processed"

QUARANTINE_DIR = "data/quarantine"

ZERO_FRAME_THRESHOLD = 5
# if more than 5 frames are all-zero, flag it


os.makedirs(
    QUARANTINE_DIR,
    exist_ok=True
)


for class_name in os.listdir(DATA_DIR):

    class_path = os.path.join(
        DATA_DIR,
        class_name
    )

    if not os.path.isdir(class_path):
        continue


    for file in os.listdir(class_path):

        if not file.endswith(".npy"):
            continue

        path = os.path.join(
            class_path,
            file
        )

        data = np.load(path)


        # Count frames where all 63 features are zero
        zero_frames = np.sum(
            np.all(data == 0, axis=1)
        )


        if zero_frames > ZERO_FRAME_THRESHOLD:

            print(
                "BAD SAMPLE:",
                file,
                "zero_frames=",
                zero_frames
            )

            # move instead of delete
            target_dir = os.path.join(
                QUARANTINE_DIR,
                class_name
            )

            os.makedirs(
                target_dir,
                exist_ok=True
            )

            shutil.move(
                path,
                os.path.join(
                    target_dir,
                    file
                )
            )
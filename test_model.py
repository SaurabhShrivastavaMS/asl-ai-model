import os
import random
import numpy as np
import torch

from src.models.lstm_model import ASLLSTM

print("Testing model on all files in data/processed...")
# -----------------------------
# CONFIG
# -----------------------------
MODEL_PATH = "models/lstm_v1.pth"

DATA_PATH = "data/processed"

SAMPLES_PER_CLASS = 5

LABEL_MAP = {
    0: "HELLO",
    1: "THANKYOU",
    2: "YES",
    3: "NO",
    4: "HELP",
    5: "BACKGROUND"
}


CLASS_TO_ID = {
    v:k for k,v in LABEL_MAP.items()
}


# -----------------------------
# LOAD MODEL
# -----------------------------
device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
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

model.to(device)

model.eval()


# -----------------------------
# TEST ALL FILES
# -----------------------------
with torch.no_grad():

    for true_class in os.listdir(
        DATA_PATH
    ):

        class_dir = os.path.join(
            DATA_PATH,
            true_class
        )

        if not os.path.isdir(
            class_dir
        ):
            continue

        all_files = [
            f for f in os.listdir(
                class_dir
            )
            if f.endswith(".npy")
        ]

        if len(all_files) == 0:
            continue


        # Randomly choose up to 5
        test_files = random.sample(
            all_files,
            min(
                SAMPLES_PER_CLASS,
                len(all_files)
            )
        )

        print(
            "\n"
            + "="*60
        )

        print(
            f"Testing class: {true_class}"
        )

        print(
            "="*60
        )


        for file in test_files:

            if not file.endswith(
                ".npy"
            ):
                continue


            path = os.path.join(
                class_dir,
                file
            )

            data = np.load(path)


            if data.shape != (
                30,
                189
            ):
                print(
                    "Skipping bad file:",
                    file
                )
                continue


            x = torch.tensor(
                data,
                dtype=torch.float32
            )

            x = x.unsqueeze(0).to(
                device
            )

            logits = model(x)

            probs = torch.softmax(
                logits,
                dim=1
            )

            probs_np = (
                probs
                .cpu()
                .numpy()[0]
            )


            pred_idx = np.argmax(
                probs_np
            )

            pred_class = LABEL_MAP[
                pred_idx
            ]


            # -------------------------
            # PRINT RESULTS
            # -------------------------
            print(
                f"\nFile: {file}"
            )

            print(
                f"TRUE: {true_class}"
            )

            print(
                f"PRED: {pred_class}"
            )

            print(
                "Scores:"
            )

            for i in range(6):

                print(
                    f"  {LABEL_MAP[i]:12}"
                    f"{probs_np[i]:.4f}"
                )
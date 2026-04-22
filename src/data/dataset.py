import os
import numpy as np
import torch

from torch.utils.data import Dataset


# ---------------------------------
# Label mapping
# ---------------------------------
LABEL_MAP = {
    "HELLO": 0,
    "THANKYOU": 1,
    "YES": 2,
    "NO": 3,
    "HELP": 4,
    "BACKGROUND": 5
}


# ---------------------------------
# Custom Dataset
# ---------------------------------
class ASLDataset(Dataset):

    def __init__(
        self,
        data_path="data/processed"
    ):

        self.samples = []

        self.labels = []


        # Load all action folders
        for action, label in LABEL_MAP.items():

            action_path = os.path.join(
                data_path,
                action
            )

            if not os.path.exists(
                action_path
            ):
                continue


            for file in os.listdir(
                action_path
            ):

                if not file.endswith(
                    ".npy"
                ):
                    continue


                file_path = os.path.join(
                    action_path,
                    file
                )

                data = np.load(
                    file_path
                )


                # -------------------------
                # Shape check
                # -------------------------
                if data.shape != (
                    30,
                    189
                ):

                    print(
                        f"Skipping bad file: "
                        f"{file}"
                    )

                    continue


                # -------------------------
                # Skip fully empty samples
                # -------------------------
                if np.all(
                    data == 0
                ):

                    print(
                        f"Skipping empty sample: "
                        f"{file}"
                    )

                    continue


                # -------------------------
                # Skip samples with too many
                # zero frames
                # -------------------------
                zero_frames = np.sum(
                    np.all(
                        data == 0,
                        axis=1
                    )
                )

                if zero_frames > 2:

                    print(
                        f"Skipping poor sample: "
                        f"{file}"
                    )

                    continue


                self.samples.append(
                    data
                )

                self.labels.append(
                    label
                )


        # Convert to arrays
        self.samples = np.array(
            self.samples,
            dtype=np.float32
        )

        self.labels = np.array(
            self.labels
        )


        print(
            f"\nLoaded "
            f"{len(self.samples)} "
            f"samples"
        )


    def __len__(self):

        return len(
            self.samples
        )


    def __getitem__(
        self,
        idx
    ):

        x = torch.tensor(
            self.samples[idx]
        )

        y = torch.tensor(
            self.labels[idx]
        )

        return x, y
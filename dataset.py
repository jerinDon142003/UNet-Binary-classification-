# Role on dataset
# - Load your image
# - Load the matching mask
# - Convert them to Tensors
# - Return them in a format the model understands

# Read filenames, join folder paths and Navigate directories.
import os

#  PIL is used to open image files and convert images to RGB or grayscale.
from PIL import Image

# Need to convert images to tensors
import torch

# we must inherit from Dataset so that PyTorch can work with our custom dataset.
from torch.utils.data import Dataset
import numpy as np


class SegamentationDataset(Dataset):
    # Points to the image_dirctory and the masks_directory.
    def __init__(self, image_dir, mask_dir):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        # os.listdir() loads all file names only file name not file path from a directory and stores them inside your class for later use.
        self.images = os.listdir(image_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        # Every time DataLoader asks for a batch, this function is called.
        # This create something like image_path= "data/images/1.png"
        # os.path.join() is used because it automatically uses correct slashes, works both on windows, linus and even mac.
        image_name = self.images[index]
        base_name = os.path.splitext(image_name)[0]

        img_path = os.path.join(self.image_dir, image_name)
        mask_path = os.path.join(self.mask_dir, base_name + "_mask.gif")

        # Open the image and mask using PIL (Image) and convert them to RGB and grayscale respective numbers.
        image = np.array(
            (Image.open(img_path).convert("RGB")).resize((128, 128))
        )  # 256 if gpu
        mask = np.array(
            (Image.open(mask_path).convert("L")).resize((128, 128))
        )  # Convert mask to grayscale

        mask = (mask > 0).astype(np.float32)  # Convert mask to binary (0 and 1)

        # Convert the image and mask to Pytorch tensors
        image = (
            torch.tensor(image).permute(2, 0, 1).float() / 255.0
        )  # Convert to (C, H, W) format and normalize to [0, 1] by dividing by 255.0
        mask = torch.tensor(mask).float()

        return image, mask

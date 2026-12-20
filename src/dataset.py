import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class SyntheticDepthDataset(Dataset):
    def __init__(self, split="train", img_size=256):
        self.root = os.path.join("data", split)
        self.rgb_dir = os.path.join(self.root, "rgb")
        self.depth_dir = os.path.join(self.root, "depth")
        self.files = sorted(os.listdir(self.rgb_dir))
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name = self.files[idx]
        stem = os.path.splitext(name)[0]

        img_bgr = cv2.imread(os.path.join(self.rgb_dir, name))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_tensor = self.transform(img_rgb)

        depth = np.load(os.path.join(self.depth_dir, f"{stem}.npy"))
        depth_tensor = torch.from_numpy(depth).unsqueeze(0).float()

        return img_tensor, depth_tensor

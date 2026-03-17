from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader as PytorchDataLoader

from torchvision import transforms as T

import os
import random


def exists(val):
    return val is not None

def identity(t, *args, **kwargs):
    return t

def pair(val):
    return val if isinstance(val, tuple) else (val, val)

'''
This is the dataset class for Sthv2 dataset.
The dataset is a list of folders, each folder contains a sequence of frames.
You have to change the dataset class to fit your dataset for custom training.
'''

class ImageVideoDataset(Dataset):
    def __init__(
        self,
        folder,
        image_size,
        offset=5,
    ):
        super().__init__()
        
        self.folder = folder
        self.folder_list = os.listdir(folder)
        self.image_size = image_size
      
        self.offset = offset

        self.transform = T.Compose([
            T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
            T.Resize(image_size),
            T.ToTensor(),
        ])
        self.max_retries = 20


    def __len__(self):
        return len(self.folder_list) ## length of folder list is not exact number of frames; TODO: change this to actual number of frames
    
    def _frame_number(self, name):
        stem = os.path.splitext(name)[0]
        if not stem.startswith("img_"):
            return None
        suffix = stem[4:]
        return int(suffix) if suffix.isdigit() else None

    def _list_frame_files(self, episode_dir):
        files = []
        for name in os.listdir(episode_dir):
            frame_num = self._frame_number(name)
            if frame_num is None:
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext not in {".jpg", ".jpeg", ".png"}:
                continue
            files.append((frame_num, name))
        files.sort(key=lambda x: x[0])
        return [name for _, name in files]

    def __getitem__(self, index):
        dataset_len = self.__len__()
        if dataset_len == 0:
            raise RuntimeError(f"No episode folders found in {self.folder}")

        last_exc = None
        cur_index = index % dataset_len

        for _ in range(self.max_retries):
            try:
                folder = self.folder_list[cur_index]
                episode_dir = os.path.join(self.folder, folder)
                img_list = self._list_frame_files(episode_dir)
                if len(img_list) < 2:
                    raise RuntimeError(f"Not enough valid frames in {episode_dir}")

                first_frame_idx = random.randint(0, len(img_list) - 1)
                second_frame_idx = min(first_frame_idx + self.offset, len(img_list) - 1)

                first_path = os.path.join(episode_dir, img_list[first_frame_idx])
                second_path = os.path.join(episode_dir, img_list[second_frame_idx])

                with Image.open(first_path) as img:
                    transform_img = self.transform(img).unsqueeze(1)
                with Image.open(second_path) as next_img:
                    next_transform_img = self.transform(next_img).unsqueeze(1)

                return torch.cat([transform_img, next_transform_img], dim=1)
            except Exception as exc:
                last_exc = exc
                cur_index = random.randint(0, dataset_len - 1)

        raise RuntimeError(
            f"Failed to fetch a valid sample after {self.max_retries} retries. "
            f"Last error: {last_exc}"
        ) from last_exc

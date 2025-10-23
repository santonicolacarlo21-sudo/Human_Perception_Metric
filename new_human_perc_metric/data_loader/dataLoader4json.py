import os
import json
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from base import BaseDataLoader

class SiameseDataset(Dataset):
    def __init__(self, json_path, orig_dir, recon_dir, json_test=None, orig_test_dir=None, recon_test_dir=None,
                 transform=None, training=True, hum_perc=True):

        self.transform = transform
        self.training = training
        self.hum_perc = hum_perc    # if True use mean, else equal_is_0

        if training:
            with open(json_path, "r") as f:
                self.data = json.load(f)
            self.orig_dir = orig_dir
            self.recon_dir = recon_dir
        else:
            with open(json_test, "r") as f:
                self.data = json.load(f)
            self.orig_dir = orig_test_dir
            self.recon_dir = recon_test_dir

        # Filtra solo le immagini che esistono fisicamente nella cartella
        self.keys = [k for k in self.data.keys() if
                     os.path.exists(os.path.join(self.orig_dir, k)) and
                     os.path.exists(os.path.join(self.recon_dir, k))]
        #self.image_names = self.keys

        if len(self.keys) == 0:
            raise ValueError(f"Nessuna immagine trovata nella cartella {self.orig_dir} e {self.recon_dir}.")

    def __getitem__(self, idx):
        key = self.keys[idx]
        entry = self.data[key]

        # path per la coppia (originale, ricostruita)
        img1_path = os.path.join(self.orig_dir, key)
        img2_path = os.path.join(self.recon_dir, key)

        img1 = Image.open(img1_path).convert("RGB")
        img2 = Image.open(img2_path).convert("RGB")

        # etichetta dinamica
        if self.hum_perc:
            # calcola la media dei voti umani
            votes = [entry[f"vote_human_{i}"] for i in range(1, 8)]
            mean_val = sum(votes) / len(votes)
            # normalizza tra 0 e 1 e inverti la logica; 0 = identico, 1 = molto diverso
            val = 1.0 - (mean_val / 4.0)
            label = torch.tensor(val, dtype=torch.float32)
        else:
            label = torch.tensor(int(entry["equal_is_0"]), dtype=torch.float32)

        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)

        return img1, img2, label, key

    def __len__(self):
        return len(self.keys)


class SiameseDataLoader(BaseDataLoader):
    def __init__(self, 
                 json_path, orig_dir, recon_dir,
                 batch_size,
                 json_test=None, orig_test_dir=None, recon_test_dir=None,
                 shuffle=True, validation_split=0.0, num_workers=1,
                 training=True, hum_perc=True):
        
        trsfm = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        dataset = SiameseDataset(
            json_path=json_path,
            orig_dir=orig_dir,
            recon_dir=recon_dir,
            json_test=json_test,
            orig_test_dir=orig_test_dir,
            recon_test_dir=recon_test_dir,
            transform=trsfm,
            training=training,
            hum_perc=hum_perc,
            
        )

        super().__init__(dataset, batch_size, shuffle, validation_split, num_workers)
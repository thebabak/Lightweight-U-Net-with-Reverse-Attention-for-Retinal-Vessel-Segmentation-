import os
import zipfile
from glob import glob
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from fara_unet import FARA_UNet
import torch.optim as optim
import torch.nn as nn

# --- Unzip datasets if not already done ---
def unzip_all():
    for fname in [
        'DRIVE – Digital Retinal Images for Vessel Extraction-training.zip',
        'DRIVE – Digital Retinal Images for Vessel Extraction-test.zip',
        'CHASE-DB1_-_Retinal_Vessel_Reference.zip',
        'HRF_-_High-Resolution_Fundus_Image.zip',
    ]:
        if os.path.exists(fname):
            outdir = fname.replace('.zip', '')
            if not os.path.exists(outdir):
                with zipfile.ZipFile(fname, 'r') as zf:
                    zf.extractall(outdir)

# --- Simple DRIVE dataset loader ---

# --- Generic dataset for DRIVE, CHASE_DB1, HRF ---
class RetinalDataset(Dataset):
    def __init__(self, img_mask_pairs, transform=None):
        self.img_mask_pairs = img_mask_pairs
        self.transform = transform
    def __len__(self):
        return len(self.img_mask_pairs)
    def __getitem__(self, idx):
        img_path, mask_path = self.img_mask_pairs[idx]
        img = Image.open(img_path).convert('L')
        # If mask is a JSON file (HRF), convert to mask image
        if mask_path.lower().endswith('.json'):
            import json
            with open(mask_path, 'r') as f:
                ann = json.load(f)
            mask = Image.new('L', img.size, 0)
            from PIL import ImageDraw
            draw = ImageDraw.Draw(mask)
            for shape in ann.get('shapes', []):
                points = shape.get('points', [])
                if points:
                    draw.polygon([tuple(pt) for pt in points], outline=255, fill=255)
        else:
            mask = Image.open(mask_path).convert('L')
        if self.transform:
            img = self.transform(img)
            mask = self.transform(mask)
        # Normalize mask to [0,1] if max > 1
        if mask.max() > 1:
            mask = mask / 255.0
        mask = (mask > 0.5).float()
        return img, mask

def find_drive_pairs(root, split):
    # Adjusted for your folder structure
    if split == 'training':
        drive_root = os.path.join(root, 'DRIVE – Digital Retinal Images for Vessel Extraction-training', 'training')
        img_dir = os.path.join(drive_root, 'images')
        mask_dir = os.path.join(drive_root, '1st_manual')
        img_files = sorted([f for f in glob(os.path.join(img_dir, '*')) if f.lower().endswith(('.tif', '.png', '.jpg'))])
        mask_files = sorted([f for f in glob(os.path.join(mask_dir, '*')) if f.lower().endswith(('.gif', '.png', '.jpg', '.tif'))])
        img_stems = [os.path.splitext(os.path.basename(f))[0].replace('_training','') for f in img_files]
        mask_map = {os.path.splitext(os.path.basename(f))[0].replace('_manual1',''): f for f in mask_files}
    else:
        drive_root = os.path.join(root, 'DRIVE – Digital Retinal Images for Vessel Extraction-test', 'test')
        img_dir = os.path.join(drive_root, 'images')
        mask_dir = os.path.join(drive_root, 'mask')
        img_files = sorted([f for f in glob(os.path.join(img_dir, '*')) if f.lower().endswith(('.tif', '.png', '.jpg'))])
        mask_files = sorted([f for f in glob(os.path.join(mask_dir, '*')) if f.lower().endswith(('.gif', '.png', '.jpg', '.tif'))])
        img_stems = [os.path.splitext(os.path.basename(f))[0].replace('_test','') for f in img_files]
        mask_map = {os.path.splitext(os.path.basename(f))[0].replace('_test_mask',''): f for f in mask_files}
    pairs = [(imgf, mask_map[stem]) for stem, imgf in zip(img_stems, img_files) if stem in mask_map]
    print(f"DRIVE {split}: {len(pairs)} pairs")
    return pairs

def find_chase_pairs(root):
    # Adjusted for your folder structure
    chase_root = os.path.join(root, 'CHASE-DB1_-_Retinal_Vessel_Reference', 'CHASE-DB1_-_Retinal_Vessel_Reference')
    img_files = sorted([f for f in glob(os.path.join(chase_root, 'Image_*.jpg'))])
    mask_files = sorted([f for f in glob(os.path.join(chase_root, 'Image_*_1stHO.png'))])
    img_stems = [os.path.splitext(os.path.basename(f))[0] for f in img_files]
    mask_map = {os.path.splitext(os.path.basename(f))[0].replace('_1stHO',''): f for f in mask_files}
    pairs = [(imgf, mask_map[stem]) for stem, imgf in zip(img_stems, img_files) if stem in mask_map]
    print(f"CHASE_DB1: {len(pairs)} pairs")
    return pairs

def find_hrf_pairs(root):
    # Adjusted for your folder structure
    hrf_root = os.path.join(root, 'HRF_-_High-Resolution_Fundus_Image', 'HRF_-_High-Resolution_Fundus_Image', 'ds', 'img')
    mask_root = os.path.join(root, 'HRF_-_High-Resolution_Fundus_Image', 'HRF_-_High-Resolution_Fundus_Image', 'ds', 'ann')
    img_files = sorted([f for f in glob(os.path.join(hrf_root, '*')) if f.lower().endswith(('.jpg', '.png', '.tif', '.JPG'))])
    mask_files = sorted([f for f in glob(os.path.join(mask_root, '*')) if f.lower().endswith('.json')])
    img_stems = [os.path.splitext(os.path.basename(f))[0] for f in img_files]
    mask_map = {os.path.splitext(os.path.basename(f))[0]: f for f in mask_files}
    pairs = []
    for stem, imgf in zip(img_stems, img_files):
        if stem in mask_map:
            pairs.append((imgf, mask_map[stem]))
    print(f"HRF: {len(pairs)} pairs (with JSON masks)")
    return pairs

def get_dataloaders(batch_size=4):
    import torchvision.transforms.functional as TF
    import random
    import cv2
    class AdvancedAugment:
        def __call__(self, img):
            # CLAHE
            np_img = np.array(img)
            if len(np_img.shape) == 2:
                np_img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(np_img)
            img = Image.fromarray(np_img)
            # Random gamma
            gamma = random.uniform(0.8, 1.2)
            img = TF.adjust_gamma(img, gamma)
            return img

    transform = T.Compose([
        AdvancedAugment(),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1),
        T.RandomAffine(degrees=30, translate=(0.1,0.1), scale=(0.9,1.1), shear=10),
        T.RandomResizedCrop((512, 512), scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        T.RandomRotation(30),
        T.Resize((512, 512)),
        T.ToTensor(),
    ])
    # Collect all pairs from all datasets
    drive_train = find_drive_pairs('.', 'training')
    drive_test = find_drive_pairs('.', 'test')
    chase = find_chase_pairs('.')
    hrf = find_hrf_pairs('.')
    all_train = drive_train + chase + hrf
    all_test = drive_test
    print(f"Total train: {len(all_train)}, test: {len(all_test)}")
    train_ds = RetinalDataset(all_train, transform=transform)
    test_ds = RetinalDataset(all_test, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size)
    return train_loader, test_loader

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for imgs, masks in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        preds = model(imgs)
        loss = criterion(preds, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
    return total_loss / len(loader.dataset)

def evaluate(model, loader, device):
    model.eval()
    dice_scores = []
    with torch.no_grad():
        for imgs, masks in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            preds = model(imgs)
            preds = (preds > 0.5).float()
            intersection = (preds * masks).sum(dim=(1,2,3))
            union = preds.sum(dim=(1,2,3)) + masks.sum(dim=(1,2,3))
            dice = (2 * intersection) / (union + 1e-8)
            dice_scores.extend(dice.cpu().numpy())
    return np.mean(dice_scores)


# Focal loss for severe imbalance
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.8, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    def forward(self, pred, target):
        bce = nn.BCELoss(reduction='none')(pred, target)
        pt = torch.exp(-bce)
        focal = self.alpha * (1-pt)**self.gamma * bce
        return focal.mean()

def dice_loss(pred, target, smooth=1e-6):
    pred = pred.contiguous()
    target = target.contiguous()
    intersection = (pred * target).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))
    dice = (2. * intersection + smooth) / (union + smooth)
    return 1 - dice.mean()

def hybrid_loss(pred, target, alpha=0.5):
    focal = FocalLoss()(pred, target)
    dsc = dice_loss(pred, target)
    return alpha * focal + (1 - alpha) * dsc

def main():
    unzip_all()
    train_loader, test_loader = get_dataloaders(batch_size=4)
    import torch
    import time
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    model = FARA_UNet(in_channels=1, out_channels=1, base_channels=64).to(device)
    optimizer = optim.Adam(model.parameters(), lr=5e-4)
    total_epochs = 300
    def simple_dice_loss(pred, target, smooth=1e-6):
        pred = torch.sigmoid(pred)
        pred = pred.contiguous()
        target = target.contiguous()
        intersection = (pred * target).sum(dim=(1,2,3))
        union = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))
        dice = (2. * intersection + smooth) / (union + smooth)
        return 1 - dice.mean()
    for epoch in range(1, total_epochs+1):
        model.train()
        total_loss = 0
        start_time = time.time()
        for i, (imgs, masks) in enumerate(train_loader):
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            preds = model(imgs)
            loss = simple_dice_loss(preds, masks)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * imgs.size(0)
            percent = 100.0 * (i+1) / len(train_loader)
            print(f"\rEpoch {epoch}/{total_epochs} [{percent:.1f}%]", end="")
        print("")
        loss = total_loss / len(train_loader.dataset)
        dice = evaluate(model, test_loader, device)
        elapsed = time.time() - start_time
        print(f"Epoch {epoch}: Loss={loss:.4f}, Test Dice={dice:.4f}, Time={elapsed:.1f}s")
        if device.type == 'cuda':
            print(f"GPU memory used: {torch.cuda.memory_allocated()//1024//1024} MB")
    torch.save(model.state_dict(), 'fara_unet_drive.pth')

if __name__ == '__main__':
    main()

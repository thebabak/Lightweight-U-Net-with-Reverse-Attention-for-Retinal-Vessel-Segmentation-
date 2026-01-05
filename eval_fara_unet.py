import os
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from train_fara_unet import RetinalDataset, find_drive_pairs, find_chase_pairs
from fara_unet import FARA_UNet
import torchvision.transforms as T
import numpy as np
from PIL import Image

# Load test data
transform = T.Compose([
    T.Resize((128,128)),
    T.ToTensor(),
])
drive_test = find_drive_pairs('.', 'test')
chase_test = find_chase_pairs('.')
test_pairs = drive_test + chase_test

test_ds = RetinalDataset(test_pairs, transform=transform)
test_loader = DataLoader(test_ds, batch_size=1)


# Device selection and reporting
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Load model
model = FARA_UNet(in_channels=1, out_channels=1, base_channels=64).to(device)
model.load_state_dict(torch.load('fara_unet_drive.pth', map_location=device))
model.eval()

# Evaluate and collect results
results = []
with torch.no_grad():
    total = len(test_loader)
    for idx, (img, mask) in enumerate(test_loader):
        img, mask = img.to(device), mask.to(device)
        pred = model(img)
        pred_bin = (pred > 0.5).float()
        intersection = (pred_bin * mask).sum().item()
        union = pred_bin.sum().item() + mask.sum().item()
        dice = (2 * intersection) / (union + 1e-8)
        results.append({'idx': idx, 'dice': dice})
        percent = 100.0 * (idx+1) / total
        print(f"\rEvaluating [{percent:.1f}%]", end="")
        # Debug: print unique values for mask and prediction
        if idx < 10:
            print(f"\nSample {idx} mask unique: ", np.unique(mask.cpu().numpy()))
            print(f"Sample {idx} pred_bin unique: ", np.unique(pred_bin.cpu().numpy()))
            print(f"Sample {idx} pred raw min/max: {pred.min().item()} / {pred.max().item()}")
            fig, axs = plt.subplots(1, 4, figsize=(12,3))
            axs[0].imshow(img[0,0].cpu(), cmap='gray')
            axs[0].set_title('Image')
            axs[1].imshow(mask[0,0].cpu(), cmap='gray')
            axs[1].set_title('Ground Truth')
            axs[2].imshow(pred_bin[0,0].cpu(), cmap='gray')
            axs[2].set_title('Prediction')
            axs[3].imshow(pred[0,0].cpu(), cmap='hot')
            axs[3].set_title('Pred Heatmap')
            for ax in axs:
                ax.axis('off')
            plt.tight_layout()
            plt.savefig(f'example_{idx}.png')
            plt.close()
    print("")
    if device.type == 'cuda':
        print(f"GPU memory used: {torch.cuda.memory_allocated()//1024//1024} MB")

# Save table
import pandas as pd
df = pd.DataFrame(results)
df.to_csv('test_results.csv', index=False)
print('Mean Dice:', df['dice'].mean())
print(df.head())

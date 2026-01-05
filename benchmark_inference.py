import time

import torch

from fara_unet import FARA_UNet
from train_fara_unet import get_dataloaders


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load model
    model = FARA_UNet(in_channels=1, out_channels=1, base_channels=64).to(device)
    state = torch.load("fara_unet_drive.pth", map_location=device)
    model.load_state_dict(state)
    model.eval()

    # Get DRIVE test loader
    _, test_loader = get_dataloaders(batch_size=4)
    num_images = len(test_loader.dataset)
    print(f"Number of test images: {num_images}")

    # Warm-up
    with torch.no_grad():
        for imgs, _ in test_loader:
            imgs = imgs.to(device)
            _ = model(imgs)
            break

    # Timed inference over multiple repeats for stable measurement
    repeats = 50
    total_images = num_images * repeats
    print(f"Benchmarking over {repeats} repeats ({total_images} total inferences)...")

    start = time.time()
    with torch.no_grad():
        for _ in range(repeats):
            for imgs, _ in test_loader:
                imgs = imgs.to(device)
                _ = model(imgs)
        if device.type == "cuda":
            torch.cuda.synchronize()
    end = time.time()

    total_time = end - start
    avg_latency = total_time / total_images  # seconds per image
    fps = 1.0 / avg_latency if avg_latency > 0 else float("inf")

    print(f"Total time: {total_time:.4f} s for {total_images} images")
    print(f"Average latency per image: {avg_latency * 1000:.3f} ms")
    print(f"Throughput: {fps:.2f} FPS")


if __name__ == "__main__":
    main()

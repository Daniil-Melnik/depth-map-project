import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import SyntheticDepthDataset

EPOCHS = 5
BATCH_SIZE = 8
LR = 1e-5


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = SyntheticDepthDataset("train")
    val_ds = SyntheticDepthDataset("val")
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    # Загрузка MiDaS_small через torch.hub
    model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
    model = model.to(device)
    model.train()

    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    os.makedirs("weights", exist_ok=True)
    best_val = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for imgs, depths in train_loader:
            imgs, depths = imgs.to(device), depths.to(device)
            optimizer.zero_grad()
            preds = model(imgs)
            # Приводим размер предсказания к размеру таргета
            if preds.shape[-2:] != depths.shape[-2:]:
                preds = nn.functional.interpolate(
                    preds.unsqueeze(1), size=depths.shape[-2:], mode="bilinear", align_corners=False
                ).squeeze(1)

            # Нормализация предсказания в [0,1] на батч
            preds_norm = (preds - preds.min()) / (preds.max() - preds.min() + 1e-8)
            loss = criterion(preds_norm, depths)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)

        train_loss /= len(train_ds)

        # Валидация
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, depths in val_loader:
                imgs, depths = imgs.to(device), depths.to(device)
                preds = model(imgs)
                if preds.shape[-2:] != depths.shape[-2:]:
                    preds = nn.functional.interpolate(
                        preds.unsqueeze(1), size=depths.shape[-2:], mode="bilinear", align_corners=False
                    ).squeeze(1)
                preds_norm = (preds - preds.min()) / (preds.max() - preds.min() + 1e-8)
                val_loss += criterion(preds_norm, depths).item() * imgs.size(0)
        val_loss /= len(val_ds)

        print(f"Epoch {epoch}/{EPOCHS} | train_L1={train_loss:.4f} | val_L1={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), "weights/midas_small_depth.pth")
            print("  -> Сохранён лучший чекпоинт")


if __name__ == "__main__":
    main()

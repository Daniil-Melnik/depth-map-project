import argparse
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from model import UNetDepth

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def load_model(weights_path):
    model = UNetDepth()
    if weights_path and os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        print(f"Загружены веса: {weights_path}")
    else:
        print("Внимание: веса не найдены, используется необученная модель")
    model.eval()
    return model

def predict_depth(model, image_path, output_path):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Не найдено изображение: {image_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    inp = transform(img_rgb).unsqueeze(0)

    with torch.no_grad():
        depth = model(inp).squeeze().cpu().numpy()

    depth = cv2.resize(depth, (img_rgb.shape[1], img_rgb.shape[0]))
    depth_norm = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    depth_vis = cv2.applyColorMap((depth_norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    cv2.imwrite(output_path, depth_vis)
    print(f"Карта глубины сохранена: {output_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="examples/depth_output.png")
    parser.add_argument("--weights", default="weights/unet_depth.pth")
    args = parser.parse_args()
    model = load_model(args.weights)
    predict_depth(model, args.input, args.output)

if __name__ == "__main__":
    main()
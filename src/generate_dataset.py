import os
import numpy as np
import cv2

IMG_SIZE = 256
TRAIN_SIZE = 200
VAL_SIZE = 40

# 5 классов объектов + фон (0)
CLASSES = ["background", "sphere", "cube", "cylinder", "cone", "pyramid"]

def render_scene(seed):
    rng = np.random.default_rng(seed)
    img = np.full((IMG_SIZE, IMG_SIZE, 3), 30, dtype=np.uint8)
    depth = np.full((IMG_SIZE, IMG_SIZE), 10.0, dtype=np.float32)  # фон далеко (z=10)
    mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

    # Горизонт / пол
    horizon = int(IMG_SIZE * 0.55)
    img[horizon:, :] = [60, 50, 45]
    depth[horizon:, :] = 8.0 + np.linspace(2.0, 0.5, IMG_SIZE - horizon)[:, None]

    num_objects = rng.integers(3, 6)
    for _ in range(num_objects):
        cls_id = int(rng.integers(1, 6))  # классы 1..5
        z = float(rng.uniform(2.0, 7.0))  # истинная глубина объекта
        cx = int(rng.integers(40, IMG_SIZE - 40))
        cy = int(rng.integers(horizon - 20, IMG_SIZE - 30))
        r = int(max(12, 90 / z))
        color = tuple(int(c) for c in rng.integers(80, 240, size=3))

        obj_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

        if cls_id == 1:  # sphere
            cv2.circle(obj_mask, (cx, cy), r, 255, -1)
        elif cls_id == 2:  # cube
            cv2.rectangle(obj_mask, (cx - r, cy - r), (cx + r, cy + r), 255, -1)
        elif cls_id == 3:  # cylinder
            cv2.rectangle(obj_mask, (cx - r // 2, cy - r), (cx + r // 2, cy + r), 255, -1)
            cv2.ellipse(obj_mask, (cx, cy - r), (r // 2, r // 4), 0, 0, 360, 255, -1)
        elif cls_id == 4:  # cone
            pts = np.array([[cx, cy - r], [cx - r, cy + r], [cx + r, cy + r]], np.int32)
            cv2.fillPoly(obj_mask, [pts], 255)
        elif cls_id == 5:  # pyramid
            pts = np.array([[cx, cy - r], [cx - r, cy], [cx, cy + r], [cx + r, cy]], np.int32)
            cv2.fillPoly(obj_mask, [pts], 255)

        # Закрашиваем объект с учётом перекрытия (ближние перекрывают дальние)
        ys, xs = np.where(obj_mask > 0)
        visible = z < depth[ys, xs]
        ys, xs = ys[visible], xs[visible]

        img[ys, xs] = color
        depth[ys, xs] = z
        mask[ys, xs] = cls_id

    # Нормализуем глубину в [0, 1] (инверсная глубина, как у MiDaS: ближе = ярче)
    inv_depth = 1.0 / np.clip(depth, 0.1, 20.0)
    norm_depth = (inv_depth - inv_depth.min()) / (inv_depth.max() - inv_depth.min() + 1e-8)

    return img, norm_depth.astype(np.float32), mask


def generate_split(split_name, count, start_seed):
    base = os.path.join("data", split_name)
    for sub in ["rgb", "depth", "masks"]:
        os.makedirs(os.path.join(base, sub), exist_ok=True)

    for i in range(count):
        img, depth, mask = render_scene(start_seed + i)
        idx = f"{i:04d}"
        cv2.imwrite(os.path.join(base, "rgb", f"{idx}.png"), img)
        np.save(os.path.join(base, "depth", f"{idx}.npy"), depth)
        cv2.imwrite(os.path.join(base, "masks", f"{idx}.png"), mask)

    print(f"[{split_name}] Сгенерировано {count} примеров. Классы: {CLASSES}")


if __name__ == "__main__":
    generate_split("train", TRAIN_SIZE, 1000)
    generate_split("val", VAL_SIZE, 5000)

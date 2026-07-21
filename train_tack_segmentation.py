"""准备并训练 TACK Tunnel Data 的隧道病害分割模型。

TACK 数据集提供像素级 mask，而不是 YOLO 检测框。本脚本将 mask 转为
Ultralytics YOLO-Seg 格式，然后训练一个三类分割模型：
    0 crack, 1 water, 2 leaching

训练完成后，将生成的 best.pt 传给 RTdert_test.py：
    YOLOSEG_MODEL_PATH=runs/tack_seg/tack/weights/best.pt \
    python3 RTdert_test.py
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image
from ultralytics import YOLO


DATASET_REPO = "TACK-project/TACK_Tunnel_Data"
PIXEL_TO_CLASS = {40: 0, 160: 1, 200: 2}
CLASS_NAMES = ["crack", "water", "leaching"]
MODEL_DIR = Path("./models")


def read_split_rows(dataset_dir: Path, split: str) -> list[str]:
    rows: list[str] = []
    for tunnel in ("TA", "TB", "TC"):
        csv_path = dataset_dir / "2_model_input" / f"{tunnel}_{split}.csv"
        with csv_path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                rows.append(row["filename"])
    return rows


def find_mask(dataset_dir: Path, image_name: str) -> Path:
    stem = Path(image_name).stem
    base, tile_id = stem.rsplit("_", 1)
    return dataset_dir / "3_mask" / f"{base}_fuse_{tile_id}_1band.png"


def mask_to_yolo_segments(mask_path: Path, width: int, height: int) -> list[str]:
    mask = np.asarray(Image.open(mask_path).convert("L"))
    labels: list[str] = []

    for pixel_value, class_id in PIXEL_TO_CLASS.items():
        binary = np.uint8(mask == pixel_value)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            if cv2.contourArea(contour) < 10:
                continue
            epsilon = 0.001 * cv2.arcLength(contour, True)
            polygon = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
            if len(polygon) < 3:
                continue
            coords = []
            for x, y in polygon:
                coords.extend((float(x) / width, float(y) / height))
            labels.append(f"{class_id} " + " ".join(f"{v:.6f}" for v in coords))

    return labels


def prepare_dataset(dataset_dir: Path, output_dir: Path) -> Path:
    if output_dir.exists():
        print(f"清理已有转换数据: {output_dir}")
        shutil.rmtree(output_dir)

    for split in ("train", "val", "test"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

        rows = read_split_rows(dataset_dir, split)
        converted = 0
        skipped = 0
        for row_filename in rows:
            image_path = dataset_dir / "3_img" / Path(row_filename).name
            mask_path = find_mask(dataset_dir, row_filename)
            if not image_path.is_file() or not mask_path.is_file():
                skipped += 1
                continue

            with Image.open(image_path) as image:
                width, height = image.size
            output_image = output_dir / "images" / split / image_path.name
            output_label = output_dir / "labels" / split / f"{image_path.stem}.txt"
            shutil.copy2(image_path, output_image)
            output_label.write_text(
                "\n".join(mask_to_yolo_segments(mask_path, width, height)),
                encoding="utf-8",
            )
            converted += 1
        print(f"{split}: 转换 {converted} 张，跳过 {skipped} 张")

    data_yaml = output_dir / "tack.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {output_dir.resolve()}",
                "train: images/train",
                "val: images/val",
                "test: images/test",
                f"names: {CLASS_NAMES}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return data_yaml


def load_base_model(model_arg: str) -> YOLO:
    """优先读取本地基础模型，首次下载后缓存到 ./models。"""
    requested = Path(model_arg).expanduser()
    if requested.is_file():
        base_path = requested
    elif requested.name == model_arg:
        base_path = MODEL_DIR / requested.name
    else:
        base_path = requested

    if base_path.is_file():
        print(f"使用本地 YOLO-Seg 基础模型: {base_path}")
        return YOLO(str(base_path))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"首次下载 YOLO-Seg 基础模型到: {base_path}")
    downloaded = Path(model_arg).name
    model = YOLO(downloaded)
    downloaded_path = Path(downloaded)
    if downloaded_path.is_file() and downloaded_path.resolve() != base_path.resolve():
        shutil.move(str(downloaded_path), str(base_path))
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="datasets/TACK_Tunnel_Data")
    parser.add_argument("--output-dir", default="datasets/tack_yolo_seg")
    parser.add_argument("--base-model", default="yolov8n-seg.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir).expanduser()
    if not dataset_dir.exists():
        print(f"下载 TACK 数据集到: {dataset_dir}")
        snapshot_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            local_dir=str(dataset_dir),
            allow_patterns=["2_model_input/*", "3_img/*", "3_mask/*"],
        )

    data_yaml = prepare_dataset(dataset_dir, Path(args.output_dir).expanduser())
    model = load_base_model(args.base_model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="runs/tack_seg",
        name="tack",
    )


if __name__ == "__main__":
    main()

"""RT-DETRv2 隧道图片批量测试。

特点：
1. 使用 Hugging Face RT-DETRv2，不使用 YOLO；
2. 模型只首次下载到 ./models，后续直接读取本地目录；
3. 图片使用重叠滑窗切片，检测框坐标会映射回原图并做 NMS；
4. 支持通过 RTDETR_MODEL_PATH 加载自己的 RT-DETRv2 微调模型。

注意：PekingU/rtdetr_v2_r18vd 是 COCO 通用权重，不能自动识别隧道专用
危险类别。要识别裂缝、渗漏、烟雾、安全帽等，需要使用对应类别的 RT-DETRv2
微调权重。
"""

from __future__ import annotations

import os
import shutil
import threading
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForSemanticSegmentation,
    RTDetrImageProcessor,
    RTDetrV2ForObjectDetection,
)


DEFAULT_IMAGES = [
    "https://r2.0rz.my/cache/jdc/imgs/frame_6-19-a3_jpg.rf.744519eebb7ce6a9b66314934a55e94e_72f8.jpg",
    "https://r2.0rz.my/cache/jdc/imgs/frame_6-19-b12_jpg.rf.cc2d8605fcea7339f86249a19840d212_1c7f.jpg",
    "https://r2.0rz.my/cache/jdc/imgs/frame_6-19-c3_jpg.rf.399e0fabc8890aafbc5de2a40de564a5_fc36.jpg",
    "https://r2.0rz.my/cache/jdc/imgs/frame_6-19-d31_jpg.rf.a5751ed1e693eb33e471cc3870caf831_a4de.jpg",
    "https://r2.0rz.my/cache/jdc/imgs/frame_6-19-k15_jpg.rf.98a5d405ec293bb3f279b0c86f9e834d_db15.jpg",
    "https://r2.0rz.my/cache/jdc/imgs/frame_a29_jpg.rf.e1763ffac5d63660f2257f6c118adf06_ac92.jpg",
    "https://r2.0rz.my/cache/jdc/imgs/frame_6-19-l33_jpg.rf.5c8f433606634b0bc1ebecc0f00b247c_7693.jpg",
    "https://r2.0rz.my/cache/jdc/imgs/frame_c104_jpg.rf.7b760a0155a074a6190ed27535b68f67_a4eb.jpg",
    "https://r2.0rz.my/cache/jdc/imgs/frame_h15_jpg.rf.f9f84f8446b74d445783d71410f3c1bd_9edc.jpg",
    "https://r2.0rz.my/cache/jdc/imgs/frame_i102_jpg.rf.3a6e7ae626dad8e4bb64515de918de5e_9d55.jpg",
]

IMAGE_SOURCES = [
    item.strip()
    for item in os.getenv("IMAGE_SOURCE", "").split(",")
    if item.strip()
] or DEFAULT_IMAGES

MODEL_DIR = Path(os.getenv("MODEL_DIR", "./models"))
MODEL_REPO = os.getenv("RTDETR_MODEL_REPO", "PekingU/rtdetr_v2_r18vd")
MODEL_CONF = float(os.getenv("RTDETR_CONF", "0.25"))
NMS_IOU = float(os.getenv("NMS_IOU", "0.50"))
TILE_SIZE = int(os.getenv("TILE_SIZE", "640"))
TILE_OVERLAP = float(os.getenv("TILE_OVERLAP", "0.25"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "./outputs"))
YOLOSEG_CONF = float(os.getenv("YOLOSEG_CONF", "0.25"))
YOLOSEG_IMGSZ = int(os.getenv("YOLOSEG_IMGSZ", "768"))
YOLODET_CONF = float(os.getenv("YOLODET_CONF", "0.25"))
YOLODET_IMGSZ = int(os.getenv("YOLODET_IMGSZ", "768"))
YOLODET_MODEL_PATH = os.getenv("YOLODET_MODEL_PATH", "").strip()
SHOW_YOLODET_BOXES = os.getenv("SHOW_YOLODET_BOXES", "1") == "1"
YOLO_LABELS_ZH = {
    "hardhat": "安全帽",
    "mask": "口罩",
    "no-hardhat": "未戴安全帽",
    "no-mask": "未戴口罩",
    "no-safety vest": "未穿安全背心",
    "person": "人",
    "safety cone": "安全锥",
    "safety vest": "安全背心",
    "machinery": "机器",
    "vehicle": "车辆",
    "smoke": "烟雾",
    "fire": "火焰",
}
SHOW_TOP_EDGE = os.getenv("SHOW_TOP_EDGE", "0") == "1"
SHOW_RTDETR_BOXES = os.getenv("SHOW_RTDETR_BOXES", "0") == "1"
SHOW_OPENCV_ZONES = os.getenv("SHOW_OPENCV_ZONES", "1") == "1"
SHOW_ZONE_BOUNDARIES = os.getenv("SHOW_ZONE_BOUNDARIES", "0") == "1"
ZONE_ALPHA = float(os.getenv("ZONE_ALPHA", "0.04"))
ZONE_MODE = os.getenv("ZONE_MODE", "semantic").lower()
ZONE_MODEL_REPO = os.getenv(
    "ZONE_MODEL_REPO", "nvidia/segformer-b0-finetuned-ade-512-512"
)
ZONE_MODEL_MIRROR_REPO = os.getenv(
    "ZONE_MODEL_MIRROR_REPO",
    "nv-community/segformer-b0-finetuned-ade-512-512",
)
ZONE_BOUNDARY_METHOD = os.getenv("ZONE_BOUNDARY_METHOD", "adaptive").lower()
ZONE_SEARCH_PX = int(os.getenv("ZONE_SEARCH_PX", "60"))
ZONE_ADAPTIVE_WEIGHT = float(os.getenv("ZONE_ADAPTIVE_WEIGHT", "0.45"))
ZONE_MAX_DEVIATION_PX = int(os.getenv("ZONE_MAX_DEVIATION_PX", "35"))
ZONE_LINE_THICKNESS = int(os.getenv("ZONE_LINE_THICKNESS", "2"))
SHOW_ZONE_LABELS = os.getenv("SHOW_ZONE_LABELS", "0") == "1"
CEILING_CONTROL_POINTS = os.getenv(
    "CEILING_CONTROL_POINTS", "0.00,0.36;0.50,0.10;1.00,0.36"
)
FLOOR_CONTROL_POINTS = os.getenv(
    "FLOOR_CONTROL_POINTS", "0.00,0.82;0.50,0.70;1.00,0.82"
)
EDGE_CONTROL_POINTS = os.getenv(
    "EDGE_CONTROL_POINTS", "0.00,0.28;0.50,0.05;1.00,0.28"
)
LINING_LABELS = [
    label.strip()
    for label in os.getenv("LINING_LABELS", "background,crack,leakage").split(",")
]
DEVICE = os.getenv("DEVICE", "cpu")
if DEVICE == "mps":
    # Transformers 版 RT-DETRv2 当前会在位置编码中使用 float64，
    # Apple MPS 不支持该 dtype，因此自动回退 CPU。
    print("RT-DETRv2 在当前 MPS 后端不支持 float64，自动回退到 CPU")
    DEVICE = "cpu"


def get_model_path() -> Path:
    """首次下载 RT-DETRv2 到 ./models，后续只使用本地文件。"""
    local_model_path = os.getenv("RTDETR_MODEL_PATH")
    if local_model_path:
        path = Path(local_model_path).expanduser()
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"RTDETR_MODEL_PATH 不是有效模型目录: {path}")
        return path

    model_path = MODEL_DIR / MODEL_REPO.replace("/", "__")
    if (model_path / "config.json").is_file():
        print(f"使用本地 RT-DETRv2 模型: {model_path}")
        return model_path

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"首次下载 RT-DETRv2 到: {model_path}")
    snapshot_download(
        repo_id=MODEL_REPO,
        repo_type="model",
        local_dir=str(model_path),
    )
    return model_path


def get_semantic_zone_model_path() -> Path:
    """获取区域语义分割模型，首次下载后固定保存在 ./models。"""
    configured = os.getenv("ZONE_MODEL_PATH")
    if configured:
        model_path = Path(configured).expanduser()
    else:
        model_path = MODEL_DIR / ZONE_MODEL_REPO.replace("/", "__")
    if (model_path / "config.json").is_file() and any(
        (model_path / filename).is_file()
        for filename in ("model.safetensors", "pytorch_model.bin")
    ):
        print(f"使用本地区域分割模型: {model_path}")
        return model_path

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"首次下载区域分割模型到: {model_path}")
    try:
        snapshot_download(
            repo_id=ZONE_MODEL_REPO,
            repo_type="model",
            local_dir=str(model_path),
        )
    except Exception as huggingface_error:
        print(f"Hugging Face 下载失败，尝试 ModelScope 镜像: {huggingface_error}")
        try:
            from modelscope import snapshot_download as modelscope_snapshot_download
        except ImportError as error:
            raise RuntimeError(
                "区域模型下载失败；请安装 modelscope 或手动放入 ./models"
            ) from error
        modelscope_snapshot_download(
            ZONE_MODEL_MIRROR_REPO,
            local_dir=str(model_path),
        )
    return model_path


def load_semantic_zone_model() -> tuple[Any, Any] | None:
    """加载 ADE20K SegFormer；OpenCV 只负责净化它输出的像素 mask。"""
    if ZONE_MODE != "semantic":
        return None
    model_path = get_semantic_zone_model_path()
    processor = AutoImageProcessor.from_pretrained(model_path)
    model = AutoModelForSemanticSegmentation.from_pretrained(model_path).to(DEVICE)
    model.eval()
    return processor, model


def load_image(source: str) -> np.ndarray:
    if source.startswith(("http://", "https://")):
        response = requests.get(source, timeout=30)
        response.raise_for_status()
        image = Image.open(BytesIO(response.content)).convert("RGB")
    else:
        image = Image.open(source).convert("RGB")
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def sliding_tiles(image: np.ndarray):
    """生成带重叠区域的图片切片和它们在原图中的左上角坐标。"""
    height, width = image.shape[:2]
    if TILE_SIZE <= 0 or (width <= TILE_SIZE and height <= TILE_SIZE):
        yield image, 0, 0
        return

    overlap = min(max(TILE_OVERLAP, 0.0), 0.9)
    stride = max(int(TILE_SIZE * (1.0 - overlap)), 1)
    max_x = max(width - TILE_SIZE, 0)
    max_y = max(height - TILE_SIZE, 0)
    x_positions = list(range(0, max_x + 1, stride))
    y_positions = list(range(0, max_y + 1, stride))
    if x_positions[-1] != max_x:
        x_positions.append(max_x)
    if y_positions[-1] != max_y:
        y_positions.append(max_y)

    for y in y_positions:
        for x in x_positions:
            yield image[y : min(y + TILE_SIZE, height), x : min(x + TILE_SIZE, width)], x, y


def iou(box: np.ndarray, other: np.ndarray) -> float:
    x1 = max(box[0], other[0])
    y1 = max(box[1], other[1])
    x2 = min(box[2], other[2])
    y2 = min(box[3], other[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    area_b = max(0.0, other[2] - other[0]) * max(0.0, other[3] - other[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def class_aware_nms(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for class_id in sorted({item["class_id"] for item in detections}):
        candidates = sorted(
            [item for item in detections if item["class_id"] == class_id],
            key=lambda item: item["score"],
            reverse=True,
        )
        while candidates:
            best = candidates.pop(0)
            kept.append(best)
            candidates = [
                item
                for item in candidates
                if iou(best["box"], item["box"]) < NMS_IOU
            ]
    return sorted(kept, key=lambda item: item["score"], reverse=True)


def run_tiled_rtdetr(
    model: RTDetrV2ForObjectDetection,
    processor: RTDetrImageProcessor,
    image: np.ndarray,
) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    for tile, offset_x, offset_y in sliding_tiles(image):
        tile_rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
        inputs = processor(images=tile_rgb, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            outputs = model(**inputs)
        tile_height, tile_width = tile.shape[:2]
        result = processor.post_process_object_detection(
            outputs,
            target_sizes=torch.tensor([[tile_height, tile_width]], device=DEVICE),
            threshold=MODEL_CONF,
        )[0]
        for score, label_id, box in zip(
            result["scores"].detach().cpu().tolist(),
            result["labels"].detach().cpu().tolist(),
            result["boxes"].detach().cpu().numpy(),
        ):
            x1, y1, x2, y2 = box
            detections.append(
                {
                    "class_id": int(label_id),
                    "label": model.config.id2label[int(label_id)],
                    "score": float(score),
                    "box": np.array(
                        [x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y],
                        dtype=np.float32,
                    ),
                }
            )
    return class_aware_nms(detections)


def draw_detections(image: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    output = image.copy()
    for item in detections:
        x1, y1, x2, y2 = [int(value) for value in item["box"]]
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 0, 255), 2)
        text = f"{item['label']} {item['score']:.2f}"
        cv2.putText(
            output,
            text,
            (max(x1, 0), max(y1 - 6, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return output


def parse_curve_points(value: str, variable_name: str) -> list[tuple[float, float]]:
    """解析归一化的三点曲线配置，例如 0,0.36;0.5,0.1;1,0.36。"""
    points: list[tuple[float, float]] = []
    try:
        for item in value.split(";"):
            x, y = [float(part.strip()) for part in item.split(",")]
            points.append((min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)))
    except ValueError as error:
        raise ValueError(
            f"{variable_name} 格式错误，应为 x,y;x,y;x,y"
        ) from error
    if len(points) != 3:
        raise ValueError(f"{variable_name} 必须提供三个 x,y 控制点")
    return points


def bezier_curve(points: list[tuple[float, float]], width: int, height: int) -> np.ndarray:
    """根据三个归一化控制点生成像素坐标二次贝塞尔曲线。"""
    pixels = [
        np.array([x * (width - 1), y * (height - 1)], dtype=np.float32)
        for x, y in points
    ]
    curve = []
    for t in np.linspace(0.0, 1.0, 120):
        point = (
            (1 - t) ** 2 * pixels[0]
            + 2 * (1 - t) * t * pixels[1]
            + t**2 * pixels[2]
        )
        curve.append([int(point[0]), int(point[1])])
    return np.asarray(curve, dtype=np.int32)


def refine_curve_by_color(
    image: np.ndarray,
    initial_curve: np.ndarray,
    search_px: int,
) -> np.ndarray:
    """在初始曲线附近寻找颜色/亮度变化最大的真实边界。"""
    height, width = image.shape[:2]
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    # 用较大尺度平滑压制岩壁纹理，避免把纹理误当成区域边界。
    lab = cv2.GaussianBlur(lab, (0, 0), 5.0)
    light_gradient = np.abs(cv2.Sobel(lab[:, :, 0], cv2.CV_32F, 0, 1, ksize=3))
    refined = []
    radius = max(int(search_px), 5)
    for x_value, y_value in initial_curve:
        x = int(np.clip(x_value, 0, width - 1))
        initial_y = int(np.clip(y_value, 2, height - 3))
        left = max(x - 10, 0)
        right = min(x + 11, width)
        candidates = range(
            max(2, initial_y - radius), min(height - 3, initial_y + radius) + 1
        )
        best_y = initial_y
        best_score = -float("inf")
        for y in candidates:
            above_start = max(0, y - 16)
            above_end = max(above_start + 1, y - 5)
            below_start = min(height, y + 5)
            below_end = min(height, y + 16)
            above = lab[above_start:above_end, left:right].mean(axis=(0, 1))
            below = lab[below_start:below_end, left:right].mean(axis=(0, 1))
            color_difference = float(np.linalg.norm(above - below))
            edge_strength = float(light_gradient[y - 1 : y + 2, left:right].mean())
            distance_penalty = abs(y - initial_y) / radius
            score = color_difference * 1.8 + edge_strength * 0.35 - distance_penalty * 7.0
            if score > best_score:
                best_score = score
                best_y = y
        refined.append([x, best_y])

    refined_array = np.asarray(refined, dtype=np.float32)
    # 只消除像素级抖动，不把曲线重新变成硬直线。
    smoothed_y = cv2.GaussianBlur(
        refined_array[:, 1].reshape(1, -1), (0, 0), 8.0
    ).reshape(-1)
    initial_y = initial_curve[:, 1].astype(np.float32)
    delta = np.clip(
        smoothed_y - initial_y,
        -max(ZONE_MAX_DEVIATION_PX, 1),
        max(ZONE_MAX_DEVIATION_PX, 1),
    )
    refined_array[:, 1] = initial_y + np.clip(ZONE_ADAPTIVE_WEIGHT, 0.0, 1.0) * delta
    return np.rint(refined_array).astype(np.int32)


def run_semantic_zone_model(
    bundle: tuple[Any, Any], image: np.ndarray
) -> tuple[np.ndarray, dict[int, str]]:
    """生成与原图等大的 ADE20K 像素类别图。"""
    processor, model = bundle
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    inputs = processor(images=rgb, return_tensors="pt").to(DEVICE)
    with torch.inference_mode():
        outputs = model(**inputs)
    height, width = image.shape[:2]
    semantic = processor.post_process_semantic_segmentation(
        outputs, target_sizes=[(height, width)]
    )[0]
    id2label = {int(key): str(value) for key, value in model.config.id2label.items()}
    return semantic.detach().cpu().numpy().astype(np.int32), id2label


def clean_semantic_mask(mask: np.ndarray) -> np.ndarray:
    """用 OpenCV 去除语义 mask 中的孤立噪点，同时保留真实孔洞和边缘。"""
    binary = mask.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    minimum_area = max(80, int(mask.size * 0.0005))
    cleaned = np.zeros_like(binary)
    for component_id in range(1, count):
        if stats[component_id, cv2.CC_STAT_AREA] >= minimum_area:
            cleaned[labels == component_id] = 1
    return cleaned.astype(bool)


def build_semantic_zone_masks(
    semantic: np.ndarray, id2label: dict[int, str]
) -> dict[str, np.ndarray]:
    """把 ADE20K 结果压缩成墙面和地面两个区域。"""
    floor_names = {"floor", "road", "earth", "sidewalk", "path", "runway"}
    floor_ids = [
        class_id
        for class_id, label in id2label.items()
        if label.lower().strip() in floor_names
    ]
    floor = clean_semantic_mask(np.isin(semantic, floor_ids))
    # 业务上只强制区分墙面和地面：所有非地面像素归入墙面，
    # 不再把中间区域单独标成紫色 work 区域。
    wall = ~floor
    work = np.zeros_like(floor, dtype=bool)
    total = semantic.size
    print(
        "[ZONE-SegFormer] "
        f"wall={wall.sum() / total:.1%}, "
        f"floor={floor.sum() / total:.1%}"
    )
    return {"ceiling": wall, "work": work, "floor": floor}


def overlay_semantic_zones(
    image: np.ndarray,
    zone_masks: dict[str, np.ndarray],
    object_mask: np.ndarray | None = None,
) -> np.ndarray:
    """绘制墙面和地面两个语义区域，不再绘制紫色工作区。"""
    if not SHOW_OPENCV_ZONES:
        return image
    output = image.copy()
    colors = {
        "ceiling": (255, 255, 0),  # 青色：墙面/天花板
        "floor": (0, 255, 255),    # 黄色：地面
    }
    alpha = min(max(ZONE_ALPHA, 0.0), 1.0)
    thickness = max(ZONE_LINE_THICKNESS, 1)
    image_area = image.shape[0] * image.shape[1]
    for name in ("ceiling", "floor"):
        mask = zone_masks[name].copy()
        if object_mask is not None:
            mask &= ~object_mask
        color = colors[name]
        if alpha > 0 and np.any(mask):
            layer = np.empty_like(output)
            layer[:] = color
            output[mask] = cv2.addWeighted(
                output[mask], 1.0 - alpha, layer[mask], alpha, 0
            )
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )
        minimum_contour_area = (
            max(60.0, image_area * 0.0003)
        )
        filtered_contours = []
        for contour in contours:
            if cv2.contourArea(contour) < minimum_contour_area:
                continue
            x, y, contour_width, contour_height = cv2.boundingRect(contour)
            is_image_frame = (
                x <= 1
                and y <= 1
                and x + contour_width >= image.shape[1] - 1
                and y + contour_height >= image.shape[0] - 1
            )
            if not is_image_frame:
                filtered_contours.append(contour)
        cv2.drawContours(output, filtered_contours, -1, color, thickness, cv2.LINE_AA)
    return output


def build_opencv_zone_masks(image: np.ndarray) -> dict[str, np.ndarray]:
    """用 OpenCV 曲线和颜色边界划分天花板、核心工作区和地板。"""
    height, width = image.shape[:2]
    ceiling_curve = bezier_curve(
        parse_curve_points(CEILING_CONTROL_POINTS, "CEILING_CONTROL_POINTS"),
        width,
        height,
    )
    floor_curve = bezier_curve(
        parse_curve_points(FLOOR_CONTROL_POINTS, "FLOOR_CONTROL_POINTS"),
        width,
        height,
    )
    if ZONE_BOUNDARY_METHOD == "adaptive":
        ceiling_curve = refine_curve_by_color(image, ceiling_curve, ZONE_SEARCH_PX)
        floor_curve = refine_curve_by_color(image, floor_curve, ZONE_SEARCH_PX)

    ceiling_mask = np.zeros((height, width), dtype=np.uint8)
    floor_mask = np.zeros((height, width), dtype=np.uint8)
    ceiling_polygon = np.vstack(
        [np.array([[0, 0], [width - 1, 0]], dtype=np.int32), ceiling_curve[::-1]]
    )
    floor_polygon = np.vstack(
        [floor_curve, np.array([[width - 1, height - 1], [0, height - 1]], dtype=np.int32)]
    )
    cv2.fillPoly(ceiling_mask, [ceiling_polygon], 1)
    cv2.fillPoly(floor_mask, [floor_polygon], 1)
    ceiling_mask = ceiling_mask.astype(bool)
    floor_mask = floor_mask.astype(bool)
    # OpenCV 仅保留墙面/地面二分类，避免生成紫色中间工作区。
    wall_mask = ~floor_mask
    work_mask = np.zeros_like(wall_mask, dtype=bool)
    return {
        "ceiling": wall_mask,
        "work": work_mask,
        "floor": floor_mask,
        "ceiling_curve": ceiling_curve,
        "floor_curve": floor_curve,
        "boundary_method": ZONE_BOUNDARY_METHOD,
    }


def overlay_opencv_zones(
    image: np.ndarray, zone_masks: dict[str, np.ndarray]
) -> np.ndarray:
    """叠加 OpenCV 墙面/地面区域和可选边界。"""
    if not SHOW_OPENCV_ZONES:
        return image
    output = image.copy()
    colors = {
        "ceiling": (255, 0, 0),    # 蓝色：墙面
        "floor": (0, 255, 255),    # 黄色：地面
    }
    alpha = min(max(ZONE_ALPHA, 0.0), 1.0)
    for name, color in colors.items():
        mask = zone_masks[name]
        if not np.any(mask):
            continue
        layer = np.empty_like(output)
        layer[:] = color
        output[mask] = cv2.addWeighted(
            output[mask], 1.0 - alpha, layer[mask], alpha, 0
        )

    if SHOW_ZONE_BOUNDARIES:
        thickness = max(ZONE_LINE_THICKNESS, 1)
        cv2.polylines(
            output,
            [zone_masks["ceiling_curve"]],
            False,
            colors["ceiling"],
            thickness,
            cv2.LINE_AA,
        )
        cv2.polylines(
            output,
            [zone_masks["floor_curve"]],
            False,
            colors["floor"],
            thickness,
            cv2.LINE_AA,
        )
    if not SHOW_ZONE_LABELS:
        return output
    height, width = image.shape[:2]
    labels = [
        ("WALL", colors["ceiling"], (18, max(28, int(height * 0.10)))),
        ("FLOOR", colors["floor"], (18, max(28, int(height * 0.92)))),
    ]
    for label, color, origin in labels:
        cv2.putText(
            output, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA
        )
    return output


def zone_at_point(
    x: float, y: float, zone_masks: dict[str, np.ndarray]
) -> str:
    """根据一个目标中心点返回它所在的区域。"""
    height, width = zone_masks["work"].shape[:2]
    px = min(max(int(round(x)), 0), width - 1)
    py = min(max(int(round(y)), 0), height - 1)
    for name in ("ceiling", "work", "floor"):
        if zone_masks[name][py, px]:
            return "wall" if name in ("ceiling", "work") else "floor"
    return "unknown"


def load_yoloseg_model() -> Any | None:
    """加载 YOLO-Seg 权重；默认首次缓存通用分割权重到 ./models。"""
    model_path = os.getenv("YOLOSEG_MODEL_PATH")
    default_path = Path("./runs/tack_seg/tack/weights/best.pt")
    if not model_path and default_path.is_file():
        model_path = str(default_path)
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError("启用 YOLO-Seg 需要安装 ultralytics") from error

    if not model_path:
        # 先让用户无需训练就能看到“彩色 mask + 闭合轮廓”效果。
        # 这是 COCO 通用模型，只能覆盖 person/car/truck 等通用类别，
        # 不能识别 crack/water/tunnel_edge 等隧道专用类别。
        path = MODEL_DIR / "yolov8n-seg.pt"
        if not path.is_file():
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            print(f"首次下载通用 YOLO-Seg 到: {path}")
            downloaded = Path("yolov8n-seg.pt")
            YOLO("yolov8n-seg.pt")
            if downloaded.is_file() and downloaded.resolve() != path.resolve():
                shutil.move(str(downloaded), str(path))
        model_path = str(path)

    path = Path(model_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"YOLOSEG_MODEL_PATH 不存在: {path}")
    print(f"加载 YOLO-Seg 分割模型: {path}")
    return YOLO(str(path))


def run_yoloseg(model: Any, image: np.ndarray) -> Any:
    return model.predict(
        source=image,
        imgsz=YOLOSEG_IMGSZ,
        conf=YOLOSEG_CONF,
        device=DEVICE,
        retina_masks=True,
        verbose=False,
    )[0]


def load_yolodet_model() -> Any | None:
    """加载独立 YOLO-Detect 权重，用于绘制检测矩形框。"""
    model_path = YOLODET_MODEL_PATH
    if not model_path:
        default_candidates = [
            Path("models/Hansung-Cho__yolov8-ppe-detection/best.pt"),
            Path("models/e1250__safety_detection/yolo_smoke_fire.pt"),
        ]
        model_path = next(
            (str(path) for path in default_candidates if path.is_file()), ""
        )
    if not model_path:
        print("未找到 YOLO-Detect 权重，跳过 YOLO 矩形框")
        return None

    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError("启用 YOLO-Detect 需要安装 ultralytics") from error

    path = Path(model_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"YOLODET_MODEL_PATH 不存在: {path}")
    print(f"加载 YOLO-Detect 模型: {path}")
    return YOLO(str(path))


def run_yolodet(model: Any, image: np.ndarray) -> Any:
    return model.predict(
        source=image,
        imgsz=YOLODET_IMGSZ,
        conf=YOLODET_CONF,
        device=DEVICE,
        verbose=False,
    )[0]


def overlay_yolodet_boxes(
    image: np.ndarray,
    result: Any,
    zone_masks: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """绘制 YOLO-Detect 检测矩形框、类别和置信度。"""
    if not SHOW_YOLODET_BOXES or result is None or result.boxes is None:
        return image

    output = image.copy()
    boxes = result.boxes.xyxy.detach().cpu().numpy()
    class_ids = result.boxes.cls.detach().cpu().tolist()
    scores = result.boxes.conf.detach().cpu().tolist()
    height, width = image.shape[:2]
    names = result.names
    for box, class_id, score in zip(boxes, class_ids, scores):
        x1, y1, x2, y2 = [int(round(value)) for value in box]
        x1 = int(np.clip(x1, 0, width - 1))
        y1 = int(np.clip(y1, 0, height - 1))
        x2 = int(np.clip(x2, 0, width - 1))
        y2 = int(np.clip(y2, 0, height - 1))
        class_id = int(class_id)
        if isinstance(names, dict):
            label = str(names.get(class_id, f"class_{class_id}"))
        else:
            label = str(names[class_id]) if class_id < len(names) else f"class_{class_id}"
        label_zh = YOLO_LABELS_ZH.get(label.strip().lower(), label)
        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        zone = zone_at_point(center_x, center_y, zone_masks) if zone_masks else "unknown"
        color = (0, 165, 255)  # 橙色：YOLO-Detect 矩形框
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        text = f"{label_zh} {float(score):.2f}"
        text_y = max(y1 - 8, 20)
        cv2.putText(
            output,
            text,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
        print(f"[YOLO-Det][{zone:7s}] {label_zh:16s} {float(score):.3f} [{x1}, {y1}, {x2}, {y2}]")
    return output


def yoloseg_union_mask(result: Any, shape: tuple[int, int, int]) -> np.ndarray | None:
    """合并所有 YOLO 实例 mask，供区域层避开人员和机器。"""
    if result is None or result.masks is None:
        return None
    height, width = shape[:2]
    masks = result.masks.data.detach().cpu().numpy()
    combined = np.zeros((height, width), dtype=bool)
    for mask in masks:
        resized = cv2.resize(
            mask.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST
        )
        combined |= resized > 0.5
    return combined if np.any(combined) else None


def overlay_yoloseg(
    image: np.ndarray,
    result: Any,
    zone_masks: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """叠加 YOLO-Seg mask，并绘制参考图风格的彩色实例轮廓。"""
    output = image.copy()
    if result.masks is None or result.boxes is None:
        return output

    masks = result.masks.data.detach().cpu().numpy()
    class_ids = result.boxes.cls.detach().cpu().tolist()
    scores = result.boxes.conf.detach().cpu().tolist()
    height, width = image.shape[:2]
    colors = [
        (0, 0, 255),     # crack
        (255, 0, 0),     # water
        (0, 165, 255),   # leaching
        (255, 0, 255),
        (0, 255, 255),
        (0, 255, 0),
        (255, 255, 0),
    ]
    polygons = result.masks.xy
    for mask, polygon, class_id, score in zip(masks, polygons, class_ids, scores):
        mask = cv2.resize(
            mask.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST
        ) > 0.5
        class_id = int(class_id)
        if isinstance(result.names, dict):
            label = str(result.names.get(class_id, f"class_{class_id}"))
        else:
            label = str(
                result.names[class_id]
                if class_id < len(result.names)
                else f"class_{class_id}"
            )
        machine_labels = {
            "bicycle", "car", "motorcycle", "bus", "train", "truck",
            "boat", "forklift", "excavator", "machinery", "machine",
        }
        if label.lower() == "person":
            outline_color = (0, 255, 255)       # 黄色外轮廓：人员
            fill_color = (0, 0, 255)            # 红色半透明填充
        elif label.lower() in machine_labels:
            outline_color = (255, 0, 255)       # 紫色：车辆/机器
            fill_color = (255, 0, 255)
        else:
            outline_color = colors[class_id % len(colors)]
            fill_color = outline_color
        fill = np.asarray(fill_color, dtype=np.uint8)
        if np.any(mask):
            color_layer = np.empty_like(output)
            color_layer[:] = fill
            output[mask] = cv2.addWeighted(
                output[mask], 0.65, color_layer[mask], 0.35, 0
            )
        polygon_points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        polygon_draw = polygon_points.astype(np.int32).reshape(-1, 1, 2)
        if len(polygon_draw) >= 3:
            cv2.polylines(
                output,
                [polygon_draw],
                isClosed=True,
                color=outline_color,
                thickness=2,
                lineType=cv2.LINE_AA,
            )
        zone = "unknown"
        if zone_masks is not None and len(polygon_points) >= 3:
            center_x = float(np.mean(polygon_points[:, 0]))
            center_y = float(np.mean(polygon_points[:, 1]))
            zone = zone_at_point(center_x, center_y, zone_masks)
        print(f"[YOLO-Seg][{zone:7s}] {label:16s} {float(score):.3f}")
    return output


def parse_edge_control_points() -> list[tuple[float, float]]:
    points = []
    for item in EDGE_CONTROL_POINTS.split(";"):
        x, y = [float(value.strip()) for value in item.split(",")]
        points.append((min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)))
    if len(points) != 3:
        raise ValueError("EDGE_CONTROL_POINTS 必须是三个 x,y 点，例如 0,0.28;0.5,0.05;1,0.28")
    return points


def curved_edge_polygon(width: int, height: int) -> np.ndarray:
    """根据三个归一化控制点生成平滑的二次贝塞尔拱线。"""
    points = parse_edge_control_points()
    p0 = np.array([points[0][0] * (width - 1), points[0][1] * (height - 1)])
    p1 = np.array([points[1][0] * (width - 1), points[1][1] * (height - 1)])
    p2 = np.array([points[2][0] * (width - 1), points[2][1] * (height - 1)])
    curve = []
    for t in np.linspace(0.0, 1.0, 80):
        point = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2
        curve.append([int(point[0]), int(point[1])])
    return np.asarray(curve, dtype=np.int32)


def extract_learned_edge_mask(result: Any, shape: tuple[int, int, int]) -> np.ndarray | None:
    """查找 YOLO-Seg 中名为 tunnel_edge/edge/boundary 的真实分割结果。"""
    if result.masks is None or result.boxes is None:
        return None
    height, width = shape[:2]
    masks = result.masks.data.detach().cpu().numpy()
    class_ids = result.boxes.cls.detach().cpu().tolist()
    learned_mask = np.zeros((height, width), dtype=bool)
    for mask, class_id in zip(masks, class_ids):
        class_id = int(class_id)
        if isinstance(result.names, dict):
            label = str(result.names.get(class_id, ""))
        else:
            label = str(result.names[class_id])
        if not any(token in label.lower() for token in ("tunnel_edge", "edge", "boundary")):
            continue
        resized = cv2.resize(
            mask.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST
        )
        learned_mask |= resized > 0.5
    return learned_mask if np.any(learned_mask) else None


def overlay_top_edge(image: np.ndarray, learned_mask: np.ndarray | None = None) -> np.ndarray:
    """优先叠加 YOLO-Seg 曲线 mask，否则绘制平滑贝塞尔拱线。"""
    if not SHOW_TOP_EDGE:
        return image
    height, width = image.shape[:2]
    overlay = image.copy()
    if learned_mask is not None:
        overlay[learned_mask] = (0, 255, 0)
        output = cv2.addWeighted(overlay, 0.25, image, 0.75, 0)
        cv2.putText(
            output, "tunnel_edge (YOLO-Seg)", (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA
        )
        return output

    curve = curved_edge_polygon(width, height)
    polygon = np.vstack([curve, [[width - 1, 0], [0, 0]]])
    cv2.fillPoly(overlay, [polygon], (255, 255, 0))
    output = cv2.addWeighted(overlay, 0.12, image, 0.88, 0)
    cv2.polylines(output, [curve], False, (255, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(
        output,
        "tunnel_edge (curved fallback)",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return output


def load_lining_model() -> Any | None:
    """可选加载隧道衬砌病害 MMSegmentation 模型。"""
    config_path = os.getenv("LINING_CONFIG")
    checkpoint_path = os.getenv("LINING_CHECKPOINT")
    if not config_path and not checkpoint_path:
        return None
    if not config_path or not checkpoint_path:
        raise RuntimeError("LINING_CONFIG 和 LINING_CHECKPOINT 必须同时设置")
    try:
        from mmseg.apis import init_model
    except ImportError as error:
        raise RuntimeError(
            "启用衬砌病害模型需要安装 mmsegmentation、mmengine 和 mmcv"
        ) from error
    print(f"加载衬砌病害模型: {checkpoint_path}")
    return init_model(config_path, checkpoint_path, device="cpu")


def run_lining_model(model: Any, image: np.ndarray) -> np.ndarray:
    from mmseg.apis import inference_model

    result = inference_model(model, image)
    mask = result.pred_sem_seg.data
    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()
    mask = np.asarray(mask)
    return mask[0].astype(np.int32) if mask.ndim == 3 else mask.astype(np.int32)


def overlay_lining_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """叠加裂缝/渗漏等衬砌病害分割结果。"""
    colors = np.array(
        [
            [0, 0, 0],       # background
            [0, 0, 255],     # crack
            [255, 0, 0],     # leakage
            [0, 165, 255],   # extra class
        ],
        dtype=np.uint8,
    )
    color_mask = colors[np.clip(mask, 0, len(colors) - 1)]
    defect = mask > 0
    output = image.copy()
    if np.any(defect):
        output[defect] = cv2.addWeighted(
            image[defect], 0.55, color_mask[defect], 0.45, 0
        )
    for class_id in np.unique(mask):
        if class_id == 0:
            continue
        label = (
            LINING_LABELS[class_id]
            if class_id < len(LINING_LABELS)
            else f"class_{class_id}"
        )
        print(f"[LINING] {label}: pixels={int((mask == class_id).sum())}")
    return output


def process_frame(
    source: str,
    image: np.ndarray,
    model: RTDetrV2ForObjectDetection,
    processor: RTDetrImageProcessor,
    semantic_zone_bundle: tuple[Any, Any] | None,
    yoloseg_model: Any | None,
    yolodet_model: Any | None,
    lining_model: Any | None,
) -> np.ndarray:
    """对内存中的一帧图片执行完整推理并返回标注图像。"""
    print(f"\n--- 处理帧: {source} ---")
    semantic_result = (
        run_semantic_zone_model(semantic_zone_bundle, image)
        if semantic_zone_bundle is not None
        else None
    )
    yoloseg_result = run_yoloseg(yoloseg_model, image) if yoloseg_model else None
    yolodet_result = run_yolodet(yolodet_model, image) if yolodet_model else None
    detections = run_tiled_rtdetr(model, processor, image)
    lining_mask = run_lining_model(lining_model, image) if lining_model else None
    print(f"切片大小: {TILE_SIZE}, 重叠率: {TILE_OVERLAP:.2f}")
    print("=== RT-DETRv2 检测结果 ===")
    for item in detections:
        box = [int(value) for value in item["box"]]
        print(f"{item['label']:16s} {item['score']:.3f} {box}")

    if semantic_result is not None:
        semantic, id2label = semantic_result
        zone_masks = build_semantic_zone_masks(semantic, id2label)
        object_mask = yoloseg_union_mask(yoloseg_result, image.shape)
        annotated = overlay_semantic_zones(image.copy(), zone_masks, object_mask)
    elif ZONE_MODE == "opencv":
        zone_masks = build_opencv_zone_masks(image)
        annotated = overlay_opencv_zones(image.copy(), zone_masks)
    else:
        zone_masks = None
        annotated = image.copy()
    annotated = overlay_yolodet_boxes(annotated, yolodet_result, zone_masks)
    if yoloseg_result is not None:
        annotated = overlay_yoloseg(annotated, yoloseg_result, zone_masks)
    learned_edge = (
        extract_learned_edge_mask(yoloseg_result, image.shape)
        if yoloseg_result is not None
        else None
    )
    annotated = overlay_top_edge(annotated, learned_edge)
    if SHOW_RTDETR_BOXES:
        annotated = draw_detections(annotated, detections)
    if lining_mask is not None:
        annotated = overlay_lining_mask(annotated, lining_mask)
    return annotated


class TunnelInferenceEngine:
    """一次加载模型并复用于图片接口和 RTSP 视频流。"""

    def __init__(self) -> None:
        self.inference_lock = threading.Lock()
        print(f"设备: {DEVICE}")
        print(f"模型目录: {MODEL_DIR}")
        self.model_path = get_model_path()
        self.processor = RTDetrImageProcessor.from_pretrained(self.model_path)
        self.model = RTDetrV2ForObjectDetection.from_pretrained(
            self.model_path
        ).to(DEVICE)
        self.model.eval()
        self.semantic_zone_bundle = load_semantic_zone_model()
        self.yoloseg_model = load_yoloseg_model()
        self.yolodet_model = load_yolodet_model()
        self.lining_model = load_lining_model()

    def infer(self, image: np.ndarray, source: str = "api") -> np.ndarray:
        with self.inference_lock:
            return process_frame(
                source,
                image,
                self.model,
                self.processor,
                self.semantic_zone_bundle,
                self.yoloseg_model,
                self.yolodet_model,
                self.lining_model,
            )


def process_image(
    source: str,
    model: RTDetrV2ForObjectDetection,
    processor: RTDetrImageProcessor,
    semantic_zone_bundle: tuple[Any, Any] | None,
    yoloseg_model: Any | None,
    yolodet_model: Any | None,
    lining_model: Any | None,
) -> None:
    image = load_image(source)
    annotated = process_frame(
        source,
        image,
        model,
        processor,
        semantic_zone_bundle,
        yoloseg_model,
        yolodet_model,
        lining_model,
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{Path(source).stem}_rtdetrv2.jpg"
    if not cv2.imwrite(str(output_path), annotated):
        raise RuntimeError(f"结果图片保存失败: {output_path}")
    print(f"结果图片已保存: {output_path.resolve()}")


def main() -> None:
    print(f"共 {len(IMAGE_SOURCES)} 张图片")
    engine = TunnelInferenceEngine()
    for source in IMAGE_SOURCES:
        process_image(
            source,
            engine.model,
            engine.processor,
            engine.semantic_zone_bundle,
            engine.yoloseg_model,
            engine.yolodet_model,
            engine.lining_model,
        )

if __name__ == "__main__":
    main()

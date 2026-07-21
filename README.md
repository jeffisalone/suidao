# 隧道图像检测 FastAPI 服务

本项目提供隧道图片和 RTSP 视频流检测接口：

- 语义分割区域划分：只区分墙面和地面的不规则多边形轮廓；可选 OpenCV 曲线区域。
- RT-DETRv2：通用目标检测框。
- YOLO-Detect：安全帽、人员、机器、车辆、烟雾、火焰等矩形框。
- YOLO-Seg：可选实例分割 mask。

区域划分算法保持在 `RTdert_test.py` 中，FastAPI 端点位于 `main.py`。

## 目录

```text
.
├── main.py                 # FastAPI 服务
├── RTdert_test.py          # 模型加载、区域划分和推理核心
├── front/                  # 无需构建的交互前端
├── train_tack_segmentation.py  # 可选：训练隧道病害分割模型
├── models/                 # 本地模型权重
├── outputs/                # 命令行批处理结果
└── requirements.txt
```

## 安装

项目使用现有虚拟环境时：

```bash
./venv/bin/pip install -r requirements.txt
```

如果从零开始：

```bash
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
```

## 启动服务

默认使用之前的不规则语义分割区域轮廓：

```bash
./start.sh
```

等价于：

```bash
ZONE_MODE=semantic \
YOLODET_MODEL_PATH=models/Hansung-Cho__yolov8-ppe-detection/best.pt \
./venv/bin/uvicorn main:app --host 0.0.0.0 --port 8000
```

启动脚本支持环境变量覆盖，例如修改端口：

```bash
PORT=8080 ZONE_MODE=semantic ./start.sh
```

如果需要测试原来的 OpenCV 曲线区域，再显式指定：

```bash
ZONE_MODE=opencv ./start.sh
```

也可以直接运行：

```bash
ZONE_MODE=semantic ./venv/bin/python main.py
```

Swagger 文档：<http://127.0.0.1:8000/docs>

简单交互前端：<http://127.0.0.1:8000/front/>

前端功能：

- 选择图片并调用图片检测接口，显示原图和检测结果。
- 输入 RTSP 地址，开启或关闭视频流检测。
- 页面通过 FastAPI 托管，不需要额外安装 Node.js 或前端构建工具。

## API

### 健康检查

```bash
curl --fail http://127.0.0.1:8000/healthz
```

正常返回：

```json
{"status":"ok","models_loaded":false}
```

`models_loaded=false` 只表示模型尚未首次推理，不代表服务异常。

### 上传图片

返回带区域和检测框的 JPG：

```bash
curl -X POST \
  -F "file=@$PWD/outputs/frame_6-19-a3_jpg.rf.744519eebb7ce6a9b66314934a55e94e_72f8_rtdetrv2.jpg" \
  http://127.0.0.1:8000/api/v1/images/infer \
  --output result.jpg
```

检查结果文件：

```bash
file result.jpg
```

应显示为 JPEG 图片。首次请求会加载模型，通常需要等待一段时间。

YOLO 检测框使用中文类别名，例如：`人`、`机器`、`车辆`、`安全帽`、`烟雾`。

### RTSP MJPEG 视频流

浏览器或支持 MJPEG 的客户端直接访问：

```text
http://127.0.0.1:8000/api/v1/rtsp/stream?url=rtsp%3A%2F%2F192.168.1.10%3A554%2Fstream%3D0
```

也可以使用 POST：

```bash
curl -N -X POST \
  -H 'Content-Type: application/json' \
  -d '{"url":"rtsp://192.168.1.10:554/stream=0"}' \
  http://127.0.0.1:8000/api/v1/rtsp/stream
```

视频流响应格式为 `multipart/x-mixed-replace`，每一帧都是 JPEG。客户端断开后，服务会释放 OpenCV 视频流句柄。

## curl 实际连接测试

先启动服务：

```bash
./start.sh
```

然后在另一个终端执行：

```bash
cd /Users/Admin/Forms/suidao

# 1. 测试 FastAPI 服务是否可访问
curl --fail --verbose http://127.0.0.1:8000/healthz

# 2. 上传项目中的真实测试图片
curl --fail -X POST \
  -F "file=@$PWD/outputs/frame_6-19-a3_jpg.rf.744519eebb7ce6a9b66314934a55e94e_72f8_rtdetrv2.jpg" \
  http://127.0.0.1:8000/api/v1/images/infer \
  --output curl-result.jpg

# 3. 确认接口返回的是图片
file curl-result.jpg
```

RTSP 测试需要替换为现场可访问的真实地址。`--max-time 10` 会在接收 10 秒后自动停止，便于验证连接，不会一直占用终端：

```bash
RTSP_URL='rtsp://用户名:密码@摄像机IP:554/实际路径'

curl --fail --no-buffer --max-time 10 \
  --get \
  --data-urlencode "url=$RTSP_URL" \
  http://127.0.0.1:8000/api/v1/rtsp/stream \
  --output rtsp-test.mjpeg || true

file rtsp-test.mjpeg
```

连接成功时，`rtsp-test.mjpeg` 应该是非空文件，内容以 MJPEG multipart 帧返回。当前项目目录没有固定 RTSP 地址，因此该项必须使用现场摄像机地址测试。

## 模型配置

默认 YOLO-Detect 权重优先级：

1. `models/Hansung-Cho__yolov8-ppe-detection/best.pt`
2. `models/e1250__safety_detection/yolo_smoke_fire.pt`

指定烟雾/火焰模型：

```bash
YOLODET_MODEL_PATH=models/e1250__safety_detection/yolo_smoke_fire.pt
```

常用环境变量：

```bash
ZONE_MODE=semantic        # 只区分墙面/地面的不规则语义分割轮廓；opencv 为曲线区域
YOLODET_CONF=0.25        # YOLO-Detect 置信度阈值
YOLODET_IMGSZ=768        # YOLO-Detect 输入尺寸
SHOW_YOLODET_BOXES=1     # 是否绘制 YOLO 矩形框
SHOW_RTDETR_BOXES=0      # 是否绘制 RT-DETRv2 矩形框
SHOW_OPENCV_ZONES=1      # 是否绘制区域填充和边界
SHOW_ZONE_BOUNDARIES=0   # 是否绘制 OpenCV 天花板/地面曲线
SHOW_TOP_EDGE=0          # 是否绘制额外的顶部辅助曲线
DEVICE=cpu               # cpu 或 cuda；Apple MPS 会按代码逻辑回退
```

## 命令行批处理

FastAPI 之外仍保留原有图片批处理入口：

```bash
ZONE_MODE=semantic ./venv/bin/python RTdert_test.py
```

指定本地图片：

```bash
IMAGE_SOURCE=/tmp/a.jpg,/tmp/b.jpg \
ZONE_MODE=semantic \
./venv/bin/python RTdert_test.py
```

## 说明

- 模型首次加载会占用较多内存和时间，服务进程只加载一次并复用模型。
- 当前 RT-DETRv2 默认是 COCO 通用权重，不能替代隧道病害专用模型。
- RTSP 推理是同步逐帧处理，CPU 速度不足时输出帧率会下降；可通过降低 `YOLODET_IMGSZ`、关闭 `SHOW_YOLODET_BOXES` 或使用更快设备降负载。

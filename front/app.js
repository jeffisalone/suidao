const imageFile = document.getElementById("imageFile");
const fileName = document.getElementById("fileName");
const imageInferButton = document.getElementById("imageInferButton");
const imageMessage = document.getElementById("imageMessage");
const originalImage = document.getElementById("originalImage");
const originalPlaceholder = document.getElementById("originalPlaceholder");
const resultImage = document.getElementById("resultImage");
const resultPlaceholder = document.getElementById("resultPlaceholder");
const rtspUrl = document.getElementById("rtspUrl");
const startStreamButton = document.getElementById("startStreamButton");
const stopStreamButton = document.getElementById("stopStreamButton");
const streamMessage = document.getElementById("streamMessage");
const streamImage = document.getElementById("streamImage");
const streamPlaceholder = document.getElementById("streamPlaceholder");
const serviceStatus = document.getElementById("serviceStatus");

let selectedFile = null;
let originalObjectUrl = null;
let resultObjectUrl = null;

function setMessage(element, text, type = "") {
  element.textContent = text;
  element.className = `message ${type}`.trim();
}

function setImagePreview(imageElement, placeholder, source) {
  if (source) {
    imageElement.src = source;
    imageElement.hidden = false;
    placeholder.hidden = true;
  } else {
    imageElement.removeAttribute("src");
    imageElement.hidden = true;
    placeholder.hidden = false;
  }
}

function revokeUrl(url) {
  if (url) {
    URL.revokeObjectURL(url);
  }
}

imageFile.addEventListener("change", () => {
  selectedFile = imageFile.files?.[0] ?? null;
  fileName.textContent = selectedFile ? selectedFile.name : "选择图片";
  imageInferButton.disabled = !selectedFile;
  setMessage(imageMessage, "");

  revokeUrl(originalObjectUrl);
  originalObjectUrl = selectedFile ? URL.createObjectURL(selectedFile) : null;
  setImagePreview(originalImage, originalPlaceholder, originalObjectUrl);

  revokeUrl(resultObjectUrl);
  resultObjectUrl = null;
  setImagePreview(resultImage, resultPlaceholder, null);
});

imageInferButton.addEventListener("click", async () => {
  if (!selectedFile) {
    return;
  }

  imageInferButton.disabled = true;
  setMessage(imageMessage, "正在检测，首次请求可能需要加载模型……");

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const response = await fetch("/api/v1/images/infer", {
      method: "POST",
      body: formData,
    });
    if (!response.ok) {
      throw new Error(await readError(response));
    }

    const resultBlob = await response.blob();
    revokeUrl(resultObjectUrl);
    resultObjectUrl = URL.createObjectURL(resultBlob);
    setImagePreview(resultImage, resultPlaceholder, resultObjectUrl);
    setMessage(imageMessage, "检测完成", "success");
  } catch (error) {
    setMessage(imageMessage, `图片检测失败：${error.message}`, "error");
  } finally {
    imageInferButton.disabled = !selectedFile;
  }
});

function readError(response) {
  return response
    .text()
    .then((text) => {
      try {
        const data = JSON.parse(text);
        return data.detail || text;
      } catch {
        return text || `HTTP ${response.status}`;
      }
    });
}

function stopStream(message = "视频流已关闭", type = "") {
  streamImage.removeAttribute("src");
  streamImage.hidden = true;
  streamPlaceholder.hidden = false;
  startStreamButton.disabled = false;
  stopStreamButton.disabled = true;
  setMessage(streamMessage, message, type);
}

startStreamButton.addEventListener("click", () => {
  const url = rtspUrl.value.trim();
  if (!url) {
    setMessage(streamMessage, "请输入 RTSP 地址", "error");
    rtspUrl.focus();
    return;
  }

  const streamEndpoint = `/api/v1/rtsp/stream?url=${encodeURIComponent(url)}&t=${Date.now()}`;
  streamImage.src = streamEndpoint;
  streamImage.hidden = false;
  streamPlaceholder.hidden = true;
  startStreamButton.disabled = true;
  stopStreamButton.disabled = false;
  setMessage(streamMessage, "正在连接 RTSP 视频流……");
});

stopStreamButton.addEventListener("click", () => stopStream());

streamImage.addEventListener("load", () => {
  setMessage(streamMessage, "RTSP 检测流已连接", "success");
});

streamImage.addEventListener("error", () => {
  if (!stopStreamButton.disabled) {
    stopStream("RTSP 视频流连接失败，请检查地址和摄像机网络", "error");
  }
});

async function checkService() {
  try {
    const response = await fetch("/healthz");
    if (!response.ok) {
      throw new Error("服务未响应");
    }
    serviceStatus.textContent = "服务在线";
    serviceStatus.classList.add("online");
  } catch {
    serviceStatus.textContent = "服务离线";
    serviceStatus.classList.add("offline");
  }
}

checkService();

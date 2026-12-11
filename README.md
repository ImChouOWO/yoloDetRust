# yoloDetRust

![Rust](https://img.shields.io/badge/Rust-2024-orange) ![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![Model](https://img.shields.io/badge/Model-ONNX-blue) ![Tasks](https://img.shields.io/badge/Tasks-Detect%20%7C%20Segment-green) ![GPU](https://img.shields.io/badge/GPU-CUDA%20%7C%20Core%20ML-green)

以 Rust 執行 YOLO 物件偵測與實例分割，支援 RTSP、USB／HDMI 擷取卡、圖片與影片。Linux／Windows 使用 CUDA，macOS 使用 Core ML。辨識結果可透過 TCP JSONL 提供給 Python 或其他服務，畫面渲染可獨立執行。

```text
影像來源 → Rust 前處理 → ONNX Runtime → 後處理
                                      ├→ main：TCP JSONL → 外部模組
                                      └→ preview：畫面／檔案／效能統計

MediaMTX RTSP → Python OpenCV ← TCP 辨識結果 → 疊圖顯示
```

設定分成設備環境與推論參數：`system.json` 由安裝器記錄本機環境；`src/config.yaml` 與 `src/preview_conf.yaml` 控制模型、來源與輸出。Git 僅提交不含個人系統路徑的設定範例，本機設定與執行紀錄不納入版本控制。

<details>
<summary><em>當前限制 / Current Limitations</em></summary>

- 支援物件偵測與實例分割；分類、姿態、OBB、語意分割與深度估計尚未實作。
- 單一 FP32 NCHW 輸入、batch=1，輸出張量須為 FP32。Rust 載入 ONNX，不能直接載入 PT。
- macOS 的 Rust 後端為 Core ML，與 PyTorch MPS 介面不同；部分算子仍可能在 CPU 執行。
- 影像逐幀解碼，尚無影格覆寫緩衝或 GPU 前後處理；更換 Rust 不保證必然比 Python 快。
- Python 預覽以最新結果疊在最新影格上，尚未依共用來源時間戳精準同步。
- 影片輸出不含音軌。USB 裝置必須提供系統可辨識的影像介面，COM 序列埠不適用。
- GPU 實際可用性取決於硬體、驅動與套件；Linux／Windows CUDA 尚未完成實機完整安裝驗證。

---

Detection and instance segmentation; FP32 NCHW I/O, batch one. Rust loads ONNX models. Core ML may assign some operators to CPU. Python overlays are approximate rather than frame-synchronized. Training, GPU preprocessing, audio preservation and a complete GUI are not included. CUDA deployment still requires validation on the target hardware.

</details>

---

## 簡介

### 系統能力

| 功能 | 內容 |
| --- | --- |
| 模型 | 載入 ONNX，讀取任務、類別與輸入尺寸 metadata |
| 後端 | `auto`、`cpu`、`cuda`、`coreml` |
| 前處理 | Letterbox、RGB、NCHW、正規化 |
| 後處理 | 分數／類別篩選、dense NMS 或 end-to-end 解碼、原圖座標還原、遮罩重建 |
| 輸入恢復 | 開啟／讀取失敗等 5 秒後重試；RTSP／USB 中斷可恢復 |
| 通訊 | Rust 為 TCP client，預設連到 `127.0.0.1:6020`；UTF-8 JSONL |
| 預覽 | 原生 FFplay 預覽；Python OpenCV 可獨立接收結果及顯示 FPS |
| 安裝 | 選擇 Python 與 venv，準備 GPU 套件、原生工具、Rust 引擎與本機環境設定 |

### 系統結構

| 模組 | 用途 |
| --- | --- |
| `src/engine.rs` | ONNX Runtime 載入、provider 設定與模型運算 |
| `src/preprocess.rs`／`src/postprocess.rs` | Letterbox、解碼、NMS 與遮罩重建 |
| `src/media.rs`／`src/retry_source.rs` | 影像解碼、輸入重試與幀號管理 |
| `src/headless.rs`／`src/tcp.rs` | 無畫面推論與 TCP 結果傳送 |
| `src/pipeline.rs`／`src/render.rs` | 原生預覽、結果存檔與耗時統計 |
| `src/install.py`／`src/python_discovery.py` | 安裝、Python 探測與版本選擇 |
| `src/project_env.py`／`src/launch.py` | 讀取 `system.json`，載入 interpreter、PATH 與原生函式庫環境 |
| 根目錄 `main.py` | Python TCP 接收、RTSP 疊圖與畫面 FPS |

---

## 專案結構

```text
yoloDetRust/
├── .github/workflows/ci.yaml
├── .gitignore
├── Cargo.toml / Cargo.lock
├── README.md
├── requirements.txt
├── install.sh / install.ps1
├── main.sh / main.ps1                 # Rust TCP 推論入口
├── preview.sh / preview.ps1           # 原生預覽入口
├── python.sh / python.ps1             # 使用所選 Python 執行指令
├── main.py                           # Python 接收與渲染
├── src/
│   ├── config.example.yaml           # 可提交的 main 設定範例
│   ├── preview_conf.example.yaml     # 可提交的 preview 設定範例
│   ├── config.yaml                   # 本機設定，安裝時建立、Git 忽略
│   ├── preview_conf.yaml             # 本機設定，安裝時建立、Git 忽略
│   ├── bin/yolo-main.rs
│   ├── main.rs / lib.rs
│   ├── engine.rs / media.rs / retry_source.rs
│   ├── headless.rs / pipeline.rs / tcp.rs
│   ├── preprocess.rs / postprocess.rs / render.rs
│   ├── config.rs / main_config.rs / result.rs / control.rs
│   ├── tests.rs
│   ├── install.py / python_discovery.py / gpu_check.py
│   ├── project_env.py / launch.py / runtime_library.py
│   ├── main.py / preview.py
│   ├── bootstrap.sh / find_python.ps1 / activate.ps1
│   ├── requirements-run.txt
│   └── weights/.gitkeep              # 自行放入模型，模型不提交
├── tests/                            # 安裝、環境與版本控制測試
├── system.json                       # 安裝器產生，Git 忽略
├── output/                           # 結果與紀錄，僅提交 .gitkeep
├── target/                           # Rust 編譯產物，Git 忽略
├── .venv/                            # 選用的虛擬環境，Git 忽略
└── .tools/                           # 本機工具及快取，Git 忽略
```

---

## 安裝

### 1. 取得專案

```bash
git clone https://github.com/ImChouOwO/yoloDetRust.git
cd yoloDetRust
```

### 2. 安裝環境

macOS／Linux：

```bash
./install.sh
```

Windows PowerShell：

```powershell
./install.ps1
```

安裝器列出可用的 **64 位元 CPython 3.10+**，多個版本時供使用者選擇，接著詢問是否使用 `.venv`。選擇不使用 venv 時，套件安裝至所選 Python 的使用者套件目錄；系統管理器保護的 Python 不強行覆寫。

找不到 Python 時，詢問「是否退出？(y/n)」：y 退出；n 可輸入系統已安裝的 Python 路徑。Windows 支援非 C 槽搜尋，也可輸入安裝資料夾。不自動下載 Python。

| 項目 | 安裝方式 |
| --- | --- |
| Python 套件 | requirements 不鎖版本，由所選 Python 的 pip 選擇相容版本 |
| venv | 由所選 Python 的標準函式庫建立並準備 pip；相容時沿用，版本不同或環境不完整時備份原 `.venv` |
| PyTorch GPU | macOS 使用 MPS；Linux／Windows 的 Python 3.10 使用 cu128，較新 Python 使用 cu130 |
| ONNX Runtime | macOS 使用 Core ML；Linux／Windows 使用 GPU distribution 與 CUDA／cuDNN 執行庫 |
| 原生工具 | FFmpeg／FFprobe／FFplay、libx264 與平台編譯工具 |
| Rust | 沿用符合需求的工具鏈或準備專案工具鏈；依 Cargo.lock 編譯 release |
| 設定檔 | 缺少本機 YAML 時，由對應 `*.example.yaml` 建立；既有設定不覆寫 |
| 驗證與紀錄 | pip check、GPU 實際運算、FFmpeg 編碼與設定檢查；成功後產生 `system.json` |

macOS GPU 安裝使用原生 arm64 Python。NVIDIA 驅動須支援對應 CUDA 版本；安裝器不安裝驅動或完整 CUDA Toolkit。首次缺少 Apple Command Line Tools 時需先完成系統安裝視窗；Windows 需要 winget。使用 Debian／Ubuntu 的系統 Python 建立 venv 時，需要對應版本的 `python3-venv` 套件。部分 Linux 套件來源可能未提供完整 FFmpeg／FFplay／libx264。

### 3. 準備模型與來源

模型與測試影片不隨 repo 提供。請將自己的 ONNX 模型放入 `src/weights/best.onnx`，再修改本機設定中的尺寸、輸出格式與來源。`weights/` 內的模型預設不加入 Git。

安裝器會自動建立本機 YAML；也可以在安裝前先複製並編輯：

```bash
cp src/config.example.yaml src/config.yaml
cp src/preview_conf.example.yaml src/preview_conf.yaml
```

```powershell
Copy-Item src/config.example.yaml src/config.yaml
Copy-Item src/preview_conf.example.yaml src/preview_conf.yaml
```

### 4. 檢查與重裝

```bash
./install.sh --check
./install.sh --dry-run
```

```powershell
./install.ps1 -Check
./install.ps1 -DryRun
```

check 使用上次記錄的環境；dry-run 只列安裝計畫。重跑安裝器可重新選擇 interpreter，無需刪除模型或設定。更換作業系統、架構或專案位置後，需重新安裝；不要直接搬用另一台設備的 `.venv`、`.tools` 或 `system.json`。

---

## 輸入資料格式

### ONNX 模型

預設範例為 `weights/best.onnx`、640×640、`output_format: dense`。這只是範例設定，須依實際模型調整。

| 格式 | predictions | 分割額外輸出 |
| --- | --- | --- |
| `dense` | `[1,4+C+M,N]`，由 Rust 執行 NMS | `[1,M,H,W]` prototypes |
| `end2end` | `[1,N,6+M]`，模型已產生最終框 | `[1,M,H,W]` prototypes |

C 為類別數、M 為遮罩通道數，偵測任務 M=0。輸出格式必須符合實際匯出的 head；不要把同一份輸出重複套用 NMS。類別與任務優先讀取模型 metadata。

PT 需先透過 Ultralytics 匯出，例如：

```bash
./python.sh -c "from ultralytics import YOLO; YOLO('src/weights/best.pt').export(format='onnx', imgsz=640, batch=1, dynamic=False, nms=None, simplify=False, opset=17, device='cpu')"
```

Windows 將 `./python.sh` 換成 `./python.ps1`。匯出後須核對模型張量形狀；不同模型／匯出版本可能有不同輸出布局。

### 影像來源

檔案相對路徑以 YAML 所在目錄解析。例如 `../input/video.mp4` 對應專案根目錄的 `input/video.mp4`。

| main `input.mode` | 設定 |
| --- | --- |
| `rtsp` | `source: rtsp://127.0.0.1:8554/camera` |
| `file` | `source: ../input/video.mp4` 或 `../input/image.jpg` |
| `usb` | 使用 `usb.macos`、`usb.windows` 或 `usb.linux` 的影像裝置設定 |

USB／HDMI 擷取卡使用 AVFoundation、DirectShow 或 V4L2；`/dev/video0` 是 Linux 通用裝置名稱，不是個人資料路徑。攝影機解析度與 FPS 必須是裝置支援的模式。preview 另外支援圖片資料夾，其 `input.kind` 為 `image`、`directory`、`video`、`camera` 或 `stream`。

---

## 推論與系統設定

### 設定檔分工

| 檔案 | 用途 | 加入 Git |
| --- | --- | --- |
| [src/config.example.yaml](src/config.example.yaml) | main 可攜設定範例 | 是 |
| [src/preview_conf.example.yaml](src/preview_conf.example.yaml) | preview 可攜設定範例 | 是 |
| `src/config.yaml` | 本機 main 設定，可含自己的來源資訊 | 否 |
| `src/preview_conf.yaml` | 本機 preview 設定 | 否 |
| `system.json` | 安裝後的 Python、venv、工具、函式庫路徑與 GPU 驗證結果 | 否 |

範例只使用相對資料路徑、工具名稱、loopback RTSP 或通用裝置名稱。請勿將個人目錄、實際攝影機密碼或私有串流位置寫回範例檔。環境中的絕對路徑由本機 `system.json` 保存，啟動入口每次讀取，不放進公開 repo。

### main 設定

`src/config.yaml` 的主要欄位如下；完整欄位及註解見範例檔：

```yaml
model:
  path: weights/best.onnx
  task: auto
  input_size: [640, 640]
  output_format: dense
input:
  mode: rtsp
  source: rtsp://127.0.0.1:8554/camera
  fps: null
  rtsp_transport: tcp
  timeout_seconds: 10
tcp:
  host: 127.0.0.1
  port: 6020
log_enabled: true
```

上方只節錄主要欄位，請保留範例中的 `runtime` 與 USB 設定。`runtime.library_path: null` 由所選環境自動定位 Runtime，無需在範例寫入系統函式庫絕對路徑。

| 參數 | 說明 |
| --- | --- |
| `runtime.device` | auto：macOS 選 Core ML，Linux／Windows 選 CUDA；亦可指定 cpu |
| `allow_cpu_fallback` | 控制 provider 建立失敗時是否整體改用 CPU，不保證所有算子都在 GPU |
| `input.fps` | null 沿用來源；正數由 FFmpeg 重採樣，並非 GPU 效能保證 |
| `timeout_seconds` | 網路讀取逾時；判定失敗後另等 5 秒重試 |
| `log_enabled` | main 的終端機紀錄開關；不影響 TCP 結果，第三方 Runtime 仍可能輸出診斷 |
| `postprocess` | 可加上 confidence、iou 等後處理設定；未提供時採預設值 |

所有模式的開啟／讀取錯誤共用 5 秒重試。正常讀完圖片、資料夾或影片會結束；因錯誤重開檔案會從頭讀取，幀號持續遞增。等待期間可按 Ctrl+C 停止，模型與既有 TCP 傳送元件不隨輸入重建。

---

## TCP 通訊格式

Rust 主動連線至 Python／其他接收端，每幀傳送一行 UTF-8 JSON，行末為 `\n`：

```json
{"frame_id":123,"time":"2026-12-11T12:00:00.123+08:00","detections":[{"x":960.0,"y":540.0,"w":120.0,"h":48.0,"conf":0.81}]}
```

| 欄位 | 說明 |
| --- | --- |
| `frame_id` | 本次程序從 0 起算的影格索引；重連後持續遞增，傳輸捨棄時可能跳號 |
| `time` | Rust 完成讀取影格時的系統時間，毫秒、固定 +08:00；不是曝光時間或原始 PTS |
| `detections` | 沒有物件時仍為空陣列；不傳送影像、遮罩、類別、track ID 或 MMSI |
| `x`／`y` | 原始影像像素座標中的框中心 |
| `w`／`h` | 像素寬高，可為小數 |
| `conf` | 信心分數，0 到 1 |

TCP 接收端必須按換行組裝訊息，一次 recv 可能只有半筆或包含多筆 JSON。傳送在背景進行，等待連線時只保留最新結果；不提供歷史補送或接收確認。

---

## 執行程式

### 本機 RTSP 測試

先依 [MediaMTX 官方文件](https://mediamtx.org/docs/features/publish-and-read) 啟動 RTSP 伺服器。MediaMTX 不包含在本專案安裝器中；FFmpeg 需要伺服器先監聽，才能發布串流。

在另一個終端機循環發布自己的影片：

```bash
ffmpeg -re -stream_loop -1 -i input/video.mp4 -an -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -f rtsp -rtsp_transport tcp rtsp://127.0.0.1:8554/camera
```

main 與 preview 的範例預設都讀取這個 RTSP URL。檔案與串流均由使用者提供。

### Rust 推論與 Python 畫面

先開啟接收端與畫面：

```bash
./python.sh main.py
```

再由另一個終端機啟動 Rust：

```bash
./main.sh
```

Windows 分別執行 `./python.ps1 main.py` 與 `./main.ps1`。Python 從同一份本機設定讀取 RTSP，背景持續接收 TCP 結果；左上角 FPS 是實際畫面更新速率，並非 Rust 辨識 FPS。超過 1 秒未更新的結果會清除框。按 q、Esc、關閉視窗或 Ctrl+C 結束 Python 預覽，Rust 程序需另外停止。

### 原生預覽

```bash
./preview.sh
```

Windows 使用 `./preview.ps1`。修改 `src/preview_conf.yaml` 的 `output.preview` 決定是否開視窗；`runtime.interactive: true` 時可輸入 v、preview on、preview off 或 q，再按 Enter 控制。關閉 FFplay 視窗只會關閉預覽，不停止推論。

### 環境與模型診斷

`python.sh`／`python.ps1` 可執行一般 Python 指令，沿用 `system.json` 的選擇與 PATH，不需手動啟用 venv。需要手動啟用時，macOS／Linux 使用 `source .venv/bin/activate`，Windows 使用 `. .venv/Scripts/Activate.ps1`。

```bash
./python.sh -m pip check
./target/release/yolo-main --config src/config.yaml --check-config
./target/release/yolo-det-rust --config src/preview_conf.yaml --check-config
```

直接使用原生引擎載入模型時，須設定 Runtime 路徑；一般執行建議使用啟動腳本自動處理。

---

## 執行輸出與效能

main 只透過 TCP 傳送結果，不存影像。preview 每次建立獨立的 `output/run_<時間>_<程序>/`：

| 輸出 | 條件／用途 |
| --- | --- |
| `model.json` | 模型與 provider 資訊 |
| `results.jsonl` | `save_json: true`；逐幀結果與耗時 |
| `images/` | `save_images: true`；標註圖片 |
| `result.mp4` | `save_video: true`；無音軌影片 |
| `summary.json` | 幀數、耗時、來源／目標 FPS 與 profiling 路徑 |
| `output/install-report.json` | 安裝環境與驗證結果 |

preview 的框為原圖 `[x1,y1,x2,y2]`；分割遮罩為裁切範圍內的 row-major、背景起算 RLE，與 COCO column-major RLE 不同。其 `nominal_timestamp_ms` 為名義 FPS 換算值，並非精確來源時間戳。

`read_ms`、`wait_ms`、`preprocess_ms`、`inference_ms`、`postprocess_ms`、`render_ms` 分別涵蓋讀取、排程、前處理、模型運算、後處理與渲染。整體 FPS 包含等待及輸出成本，不能直接以 `1000 / inference_ms` 代替。profiling 與所有輸出紀錄保留在本機。

---

## 版本控制與驗證

`.gitignore` 排除 log／JSONL、推論輸出、模型、影片、資料集、虛擬環境、工具快取、編譯產物與本機設定。repo 只保留程式碼、安裝器、測試、設定範例與必要的 `.gitkeep`；不含測試影片或預訓練權重。

| 可提交 | 僅留本機 |
| --- | --- |
| `*.example.yaml`、Rust／Python 原始碼、Cargo.lock | `src/config.yaml`、`src/preview_conf.yaml`、`system.json` |
| README、requirements、CI 與測試 | `output/` 內容、logs、`*.log`、`*.jsonl`、模型與影像資料 |

提交前可檢查：

```bash
git status --short
git ls-files -- system.json src/config.yaml src/preview_conf.yaml '*.log' '*.jsonl'
```

第二個指令應無輸出。`.gitignore` 不會自動移除已追蹤的檔案；若曾提交本機資料，需先以 `git rm --cached` 對指定檔案取消追蹤，另行處理已存在的歷史版本。透過 GitHub 網頁手動上傳時，也需自行排除本機檔案。

開發檢查：

```bash
cargo fmt --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked
python -B -m unittest discover -s tests -v
```

單元測試不需私人模型或測試影片。CI 提供 macOS／Linux／Windows Rust 檢查，以及 Python 3.10／3.13 的安裝器測試與 dry-run；不等同 GPU 實機測試。安裝後也可用 `./python.sh` 執行 Python 測試，確保使用已選定的環境。

---

## 參考資料

- [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)
- [ONNX 匯出](https://docs.ultralytics.com/integrations/onnx/)
- [ort Rust bindings](https://github.com/pykeio/ort)
- [ONNX Runtime CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
- [Core ML provider](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)
- [PyTorch 安裝](https://pytorch.org/get-started/locally/)
- [Python venv](https://docs.python.org/3/library/venv.html)
- [OpenCV HighGUI](https://docs.opencv.org/4.x/d7/dfc/group__highgui.html)
- [MediaMTX](https://mediamtx.org/docs/features/publish-and-read)

---

## License

專案授權條款尚未指定。第三方套件、模型與資料依各自授權條款使用。

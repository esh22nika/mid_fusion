# MID-Fusion: Complete Setup Guide for Windows + Docker DevContainer

> **Goal:** Clone → DevContainer → Build → Download Dataset → Run `demo_syn_2objs` (sofa & chair synthetic scene, pre-computed masks, CPU-only)

---

## Prerequisites Checklist

Before you begin, ensure the following are installed and working on your Windows host:

| Tool | Version / Notes | Check Command |
|------|----------------|---------------|
| **Git** | Any recent version | `git --version` |
| **Docker Desktop** | ≥ 4.x, WSL2 backend enabled | `docker --version` |
| **VS Code** | Latest stable | `code --version` |
| **VS Code Extension** | `ms-vscode-remote.remote-containers` | Check Extensions sidebar |
| **VcXsrv / X11** | For GUI window forwarding | See Step 3 |

> [!IMPORTANT]
> Docker Desktop must be **running** before you open the DevContainer. Ensure it's set to use the **WSL2 backend** (Settings → General → "Use WSL 2 based engine"). This is mandatory for Linux containers on Windows.

---

## Phase 1 — Clone the Repository

Open **PowerShell** or **Git Bash** on your Windows host and run:

```powershell
# Choose a convenient location — NOT inside an existing workspace
git clone https://github.com/ethz-mrl/mid-fusion.git C:\Users\Eshan\mid-fusion
cd C:\Users\Eshan\mid-fusion
```

The repository structure you will see:
```
mid-fusion/
├── .devcontainer/
│   ├── devcontainer.json       ← VS Code DevContainer spec
│   └── docker-compose.yml      ← container build + volume mounts
├── Dockerfile                  ← Ubuntu 18.04 base image
├── apps/
│   └── kfusion/
│       ├── Makefile            ← top-level build orchestrator
│       ├── CMakeLists.txt
│       └── demo/
│           └── syn_2objs.sh    ← the script you will run
├── lib/                        ← se-denseslam C++ library
└── utils/                      ← Python helper scripts
```

---

## Phase 2 — Configure the DevContainer for Windows

### 2a. Set Up X11 Display Forwarding (for the OpenGL visualizer)

The SLAM system renders a 3D window. On Linux this goes through the host's X server. On Windows you need a local X server.

1. **Download and install [VcXsrv](https://sourceforge.net/projects/vcxsrv/)**.
2. Launch **XLaunch** from the Start menu with these exact settings:
   - Display number: `0`
   - ✅ "Disable access control" (critical — equivalent to `xhost +`)
   - Start with: **Multiple windows**
3. Note your host's WSL2 IP address. Run this in PowerShell:
   ```powershell
   wsl hostname -I
   ```
   The first IP printed (e.g., `172.21.144.1`) is your `DISPLAY` host.

### 2b. Edit `docker-compose.yml` — Mount Your Data Folder

Open `.devcontainer/docker-compose.yml` in VS Code. You must change **two things**:

**Original file (from the repo):**
```yaml
version: "3.8"

services:
  midfusion:
    image: midfusion:latest
    userns_mode: host
    build:
      context: ..
      dockerfile: ./Dockerfile
    stdin_open: true
    tty: true
    network_mode: host
    environment:
      NVIDIA_DRIVER_CAPABILITIES: compute,utility,graphics
      DISPLAY: $DISPLAY
    volumes:
      - ../:/volume
      - /tmp/.X11-unix:/tmp/.X11-unix
      - /home/bxu/data/datasets:/data      # ← MUST CHANGE THIS LINE
    working_dir: /volume
    command: /bin/bash
```

**Your edited version** — replace it entirely with this (substitute your actual data path):

```yaml
version: "3.8"

services:
  midfusion:
    image: midfusion:latest
    build:
      context: ..
      dockerfile: ./Dockerfile
    stdin_open: true
    tty: true
    environment:
      # Replace 172.21.144.1 with the WSL2 IP from Step 2a
      DISPLAY: "172.21.144.1:0.0"
    volumes:
      - ../:/volume
      # Map your Windows data folder into the container at /data
      # Use forward slashes. Example:
      - C:\Users\Eshan\mid-fusion-data:/data
    working_dir: /volume
    command: /bin/bash
```

> [!WARNING]
> The original file uses `userns_mode: host` and `network_mode: host` — both are **Linux-only** Docker features that silently fail or cause errors on Windows/WSL2. Remove them. Also remove `/tmp/.X11-unix` volume — it doesn't exist on Windows; VcXsrv handles display differently.

> [!NOTE]
> The data path `C:\Users\Eshan\mid-fusion-data` is just a placeholder. You will create this folder and put the dataset inside it in Phase 3. Docker Desktop on WSL2 can mount any Windows path using the `C:\...` syntax directly in `docker-compose.yml`.

---

## Phase 3 — Download the Authors' Synthetic Dataset

The dataset is hosted on **Google Drive**. The README links to:
> https://drive.google.com/drive/folders/1DmqX59qw_U6YsmkY9aZfZ5y0Dt65N_1x

### 3a. Create the local data directory structure

```powershell
# On your Windows host (PowerShell)
mkdir C:\Users\Eshan\mid-fusion-data\midfusion\synthetic
```

### 3b. Download the synthetic dataset manually

1. Open the [Google Drive folder](https://drive.google.com/drive/folders/1DmqX59qw_U6YsmkY9aZfZ5y0Dt65N_1x) in your browser.
2. Look for the **`synthetic`** subfolder (contains the sofa + chair scene).
3. Download the entire `synthetic` folder to `C:\Users\Eshan\mid-fusion-data\midfusion\`.

### 3c. Expected directory layout after download

The `syn_2objs.sh` demo script hardcodes these paths inside the container (all under `/data/`):

```
C:\Users\Eshan\mid-fusion-data\         ← mounted as /data in container
└── midfusion/
    └── synthetic/
        ├── cam0_gt.raw                  ← RGB-D sequence (SLAMBench format)
        ├── mask_RCNN/                   ← pre-computed Mask R-CNN output
        │   ├── 0000.npz
        │   ├── 0001.npz
        │   └── ...
        └── label0/
            └── data/                   ← ground-truth segmentation labels
                ├── 0000.png
                └── ...
```

> [!NOTE]
> The **pre-computed `mask_RCNN/` folder** is the key: it contains the authors' own `.npz` mask outputs. This is exactly what lets you skip running live Mask R-CNN inference. The `syn_2objs.sh` script passes `--mask-rcnn-folder /data/midfusion/synthetic/mask_RCNN` which points directly to these files.

### 3d. (Optional) Use gdown for automated download inside a Python venv

If the Google Drive folder is accessible via direct download, you can automate this using a Python venv **on your Windows host** (not inside the container):

```powershell
# On Windows host, PowerShell — using standard Python venv only
python -m venv C:\Users\Eshan\mid-fusion-data\dl_venv
C:\Users\Eshan\mid-fusion-data\dl_venv\Scripts\Activate.ps1

pip install gdown

# Download the entire synthetic folder (replace FOLDER_ID with the actual ID
# from the Google Drive URL after /folders/)
gdown --folder "https://drive.google.com/drive/folders/1DmqX59qw_U6YsmkY9aZfZ5y0Dt65N_1x" `
      -O "C:\Users\Eshan\mid-fusion-data\midfusion" `
      --remaining-ok
```

> [!TIP]
> If `gdown` gets rate-limited, just download manually via the browser. The dataset is not excessively large for a synthetic sequence.

---

## Phase 4 — Open the Project in VS Code and Start the DevContainer

1. **Launch VS Code**.
2. **File → Open Folder** → select `C:\Users\Eshan\mid-fusion`.
3. VS Code will detect `.devcontainer/devcontainer.json` and show a notification:
   > *"Folder contains a Dev Container configuration file. Reopen in Container?"*
   
   Click **"Reopen in Container"**. If the popup doesn't appear, open the Command Palette (`Ctrl+Shift+P`) and run:
   > `Dev Containers: Reopen in Container`

4. VS Code will now:
   - Pull/build the `Ubuntu 18.04` Docker image with all dependencies (CMake, Eigen3, OpenCV, OpenMP, OpenGL, Qt5, etc.)
   - Mount the repo at `/volume` inside the container
   - Mount your data folder at `/data`
   - Attach VS Code's terminal to the running container

> [!NOTE]
> The **first build takes 5–15 minutes** because it installs all apt packages. Subsequent starts are instant since Docker caches the image layers.

**Verification:** Once the container is running, open the VS Code integrated terminal (`Ctrl+\``) and check:
```bash
# You should be inside the container at /volume
pwd          # → /volume
ls           # → apps  Dockerfile  lib  README.md  teaser  utils
cmake --version   # → cmake version 3.x
g++ --version     # → g++ (Ubuntu 6.x.x)
```

---

## Phase 5 — Build the C++ System Inside the Container

The build system uses a two-step process: the top-level `Makefile` first clones and installs **TooN** (a header-only linear algebra library), then invokes CMake.

### Step 1: Navigate to the kfusion app directory

```bash
cd /volume/apps/kfusion
```

### Step 2: Run `make` — this does everything automatically

```bash
make
```

**What this does internally:**
1. Clones TooN from GitHub and installs it locally at `apps/kfusion/TooN/install_dir/`
2. Creates `apps/kfusion/build/`
3. Runs:
   ```bash
   cmake -DCMAKE_BUILD_TYPE=Release -DTOON_INCLUDE_PATH=/volume/apps/kfusion/TooN/install_dir/include/ ..
   ```
4. Runs `make` in the build directory, compiling the `kfusion-main-openmp` binary

> [!TIP]
> To speed up compilation using all available CPU cores, you can set the `MFLAGS` variable:
> ```bash
> make MFLAGS="-j$(nproc)"
> ```
> On a quad-core machine this cuts build time roughly in half.

### Step 3: Verify the binary was produced

```bash
ls /volume/apps/kfusion/build/kfusion-main-openmp
```

You should see the file. If this outputs a path, the build succeeded.

### Common Build Errors and Fixes

| Error | Cause | Fix |
|-------|-------|-----|
| `TooN configure: command not found` | `autoconf` missing | `sudo apt install autoconf` then re-run `make` |
| `OpenCV not found` | CMake can't locate OpenCV | `sudo apt install libopencv-dev` |
| `GL/glut.h: No such file or directory` | FreeGLUT headers missing | `sudo apt install freeglut3-dev` |
| `fatal error: Eigen/Core: No such file` | Eigen3 not on include path | `sudo apt install libeigen3-dev` |

All of these **should be pre-installed by the Dockerfile**. If you hit them, run `sudo apt update && sudo apt install <pkg>` inside the container terminal.

---

## Phase 6 — Run the SLAM Pipeline on the Synthetic Dataset

### Option A: Use the `make` convenience target (recommended)

From inside `apps/kfusion/`:

```bash
make demo_syn_2objs
```

This internally calls `demo/syn_2objs.sh`, which runs:

```bash
cd /volume/apps/kfusion/build
./kfusion-main-openmp \
  --compute-size-ratio 2 \
  --fps 0 \
  --block-read False \
  --input-file /data/midfusion/synthetic/cam0_gt.raw \
  --mask-rcnn-folder /data/midfusion/synthetic/mask_RCNN \
  --icp-threshold 1e-05 \
  --mu 0.075 \
  --init-pose 0.5,0.5,0.4 \
  --integration-rate 1 \
  --volume-size 10 \
  -B 8 \
  --tracking-rate 1 \
  --volume-resolution 512 \
  --pyramid-levels 10,10,10 \
  --rendering-rate 1 \
  -k 600,600,319.5,239.5 \
  -a 0.6574,0.6126,-0.2949,-0.3248 \
  -F \
  --min-obj-ratio 0.01 \
  --absorb-outlier-bg \
  --ground-truth-segment /data/midfusion/synthetic/label0/data/
```

### Option B: Run the binary directly

If you want to call the binary directly from the build directory (useful for tweaking parameters):

```bash
cd /volume/apps/kfusion/build

./kfusion-main-openmp \
  --compute-size-ratio 2 \
  --fps 0 \
  --block-read False \
  --input-file /data/midfusion/synthetic/cam0_gt.raw \
  --mask-rcnn-folder /data/midfusion/synthetic/mask_RCNN \
  --icp-threshold 1e-05 \
  --mu 0.075 \
  --init-pose 0.5,0.5,0.4 \
  --integration-rate 1 \
  --volume-size 10 \
  -B 8 \
  --tracking-rate 1 \
  --volume-resolution 512 \
  --pyramid-levels 10,10,10 \
  --rendering-rate 1 \
  -k 600,600,319.5,239.5 \
  -a 0.6574,0.6126,-0.2949,-0.3248 \
  -F \
  --min-obj-ratio 0.01 \
  --absorb-outlier-bg \
  --ground-truth-segment /data/midfusion/synthetic/label0/data/
```

### Key Parameter Reference

| Flag | Value | Meaning |
|------|-------|---------|
| `--input-file` | `/data/midfusion/synthetic/cam0_gt.raw` | The RGB-D input (SLAMBench `.raw` format) |
| `--mask-rcnn-folder` | `/data/midfusion/synthetic/mask_RCNN` | Pre-computed instance masks (`.npz` files) — **no live GPU inference** |
| `--ground-truth-segment` | `.../label0/data/` | GT segmentation for quantitative eval |
| `-k 600,600,319.5,239.5` | fx,fy,cx,cy | Intrinsic calibration for the synthetic camera |
| `-a 0.65,0.61,-0.29,-0.32` | Quaternion | Initial camera orientation |
| `--compute-size-ratio 2` | `2` | Process at half resolution (faster, still accurate) |
| `--volume-resolution 512` | `512` | Voxel grid size per dimension |
| `--mu 0.075` | `0.075` | TSDF truncation distance |
| `-F` | flag | Enable foreground/background separation |
| `--absorb-outlier-bg` | flag | Absorb mask outliers into background |

---

## Phase 7 — Expected Output

When running correctly, you will see:

1. **A terminal log** printing per-frame tracking status, object detection events, and timing (should run at ~2–3 Hz on CPU as claimed in the paper).
2. **An OpenGL window** rendered via VcXsrv showing:
   - The fused volumetric map of the static scene
   - Separate object volumes for the sofa and chair being tracked
   - Camera pose trajectory

> [!NOTE]
> If the OpenGL window doesn't appear, check that VcXsrv is running with "Disable access control" enabled, and that your `DISPLAY` environment variable in `docker-compose.yml` matches your WSL2 host IP. You can check inside the container with `echo $DISPLAY`.

---

## Troubleshooting Reference

### Display/GUI issues

```bash
# Inside container — check DISPLAY is set
echo $DISPLAY      # Should print e.g. 172.21.144.1:0.0

# Test X11 connection
apt install -y x11-apps
xeyes              # If a pair of eyes appears in a window, X11 is working
```

### Dataset path issues

```bash
# Inside container — verify data is mounted correctly
ls /data/midfusion/synthetic/
# Expected: cam0_gt.raw  mask_RCNN/  label0/

ls /data/midfusion/synthetic/mask_RCNN/ | head -5
# Expected: 0000.npz  0001.npz  ...
```

### Build issues — dependency reference

The [GitHub Actions workflow](https://github.com/ethz-mrl/mid-fusion/blob/main/.github/workflows/main.yml) is the canonical dependency reference used by the authors themselves. If you hit any compilation error not covered above, check that file for the exact `apt-get install` commands used in CI.

### Container rebuild

If you change `docker-compose.yml` or the `Dockerfile`, force a full rebuild:
```
Command Palette → Dev Containers: Rebuild Container
```

---

## Complete Flow Summary

```mermaid
flowchart TD
    A["1. git clone repo\nC:\\Users\\Eshan\\mid-fusion"] --> B
    B["2. Edit .devcontainer/docker-compose.yml\n• Set DISPLAY to WSL2 host IP\n• Mount data folder"] --> C
    C["3. Download dataset from Google Drive\nC:\\Users\\Eshan\\mid-fusion-data\\midfusion\\synthetic\\"] --> D
    D["4. Start VcXsrv on Windows\n(Disable access control)"] --> E
    E["5. VS Code → Reopen in Container\nDocker builds Ubuntu 18.04 image"] --> F
    F["6. Inside container terminal:\ncd /volume/apps/kfusion && make"] --> G
    G["7. make demo_syn_2objs\nOR run binary directly"] --> H
    H["OpenGL window shows\nsofa + chair SLAM reconstruction"]
```

# Vaani AI: setup guide (Windows)

This guide is for running Vaani AI on a new Windows computer from a shared zip.
The project has two parts that run side by side:

- **Backend**: Python + FastAPI at `http://127.0.0.1:8000` (does the compression and runs the neural models)
- **Frontend**: React + Vite at `http://127.0.0.1:5173` (the web page you use)

Setup takes about 15–30 minutes, mostly for downloading Python packages (PyTorch is large).

---

## 1. Requirements

| Item | Version / amount | Notes |
|---|---|---|
| Windows | 10 or 11, 64-bit | |
| Python | **3.13** (project was built with 3.13.1) | https://www.python.org/downloads/ – tick **"Add python.exe to PATH"** during install |
| Node.js | **22 LTS** (any 20.19+ or 22.12+ works) | https://nodejs.org – includes `npm` |
| Disk space | about 4 GB free | mostly PyTorch inside the Python virtual environment |
| RAM | 8 GB recommended | everything runs on the CPU; no GPU needed |
| Internet | needed for installing packages | the app itself runs offline once installed |
| Browser | Chrome or Edge | needed for microphone recording |

Check the installs in a new **Command Prompt** (`Win + R`, type `cmd`, Enter):

```bat
py -3.13 --version
node --version
npm --version
```

If `py` is not found, try `python --version`. If it shows something other than 3.13, install Python 3.13 as well; the pinned package versions were tested on 3.13.

---

## 2. What the zip must contain

```
VAANI-AI\
├─ Start_Vaani_AI.bat           one-click launcher
├─ README.md, SETUP.md          documentation
├─ backend\
│  ├─ *.py                      all Python source files
│  ├─ requirements.txt          packages to install
│  ├─ requirements-full.txt     exact package list from the original PC (backup)
│  ├─ checkpoints\              trained models (REQUIRED, ~0.5 MB)
│  │   ├─ high_rate_full\       16 kbps
│  │   ├─ low_rate_full\        2 and 4 kbps
│  │   ├─ model_2ch_full\       8 kbps fallback
│  │   ├─ model_3ch_full\       8 kbps
│  │   └─ ultra_low_full\       reads old 2 kbps files only
│  └─ pretrained_models\hifigan\   HiFi-GAN vocoder (~56 MB, strongly recommended)
└─ frontend\
   ├─ src.jsx, style.css, index.html
   ├─ package.json, package-lock.json
   └─ vite.config.js
```

- **`backend\checkpoints`** is required. Without a mode's `model.pth`, that bitrate disappears from the app.
- **`backend\pretrained_models\hifigan`** should be included. If it is missing, the backend tries to download the vocoder from Hugging Face the first time you compress audio, so that first run needs internet.
- **`dataset\`** is optional (it is over 1 GB). It is only needed to retrain models, for the dataset counts on the Analytics tab, and for `test_final.py`. To keep the zip small but still run the test, include just `dataset\test\hindi\hindi_00006.wav`.

### Leave these out of the zip

| Folder | Why |
|---|---|
| `backend\venv\` | Several GB, and it only works on the PC that created it (it contains that PC's paths). It gets recreated in step 3. |
| `frontend\node_modules\` | Recreated by `npm install`. It contains Windows-specific binaries for the original PC. |
| `frontend\dist\` | Build output. Not needed for `npm run dev`. |
| `backend\__pycache__\` | Python cache, recreated automatically. |
| `outputs\` | Old results from earlier runs. Recreated automatically. |
| `.git\` | Optional. Leave it out unless your friend needs the history. |

### Making the small zip (for the person sharing it)

In Command Prompt on the original computer, copy everything except the heavy folders into a new folder on the Desktop:

```bat
robocopy "E:\VAANI-AI" "%USERPROFILE%\Desktop\VAANI-AI" /E /XD venv node_modules dist __pycache__ outputs .git dataset
```

To also include the one test recording used by `test_final.py`:

```bat
robocopy "E:\VAANI-AI\dataset\test\hindi" "%USERPROFILE%\Desktop\VAANI-AI\dataset\test\hindi" hindi_00006.wav
```

Then right-click the `VAANI-AI` folder on the Desktop and choose **Send to → Compressed (zipped) folder** (on Windows 11: **Compress to → ZIP file**). The result should be roughly 60 MB.

(`robocopy` returns exit code 1 when it copied files successfully. That is normal and not an error.)

---

## 3. Install the backend (one time)

1. Unzip to a simple path **without spaces**, for example `C:\VAANI-AI` or `D:\Projects\VAANI-AI`. Any drive letter works.
2. Open Command Prompt and go to the backend folder:

```bat
cd /d C:\VAANI-AI\backend
```

3. Create a virtual environment named `venv` (the launcher looks for exactly this name):

```bat
py -3.13 -m venv venv
```

(If you have no `py` command, use `python -m venv venv`.)

4. Install the packages. Calling `venv\Scripts\python` directly avoids needing to "activate" the environment:

```bat
venv\Scripts\python -m pip install --upgrade pip
venv\Scripts\python -m pip install -r requirements.txt
```

This downloads PyTorch and others (over 1 GB) and can take 10–20 minutes.

5. Quick check that it worked:

```bat
venv\Scripts\python -c "import torch, torchaudio, speechbrain, fastapi; print('OK', torch.__version__)"
```

If a pinned version fails to install, try the exact package list from the original PC instead:

```bat
venv\Scripts\python -m pip install -r requirements-full.txt
```

---

## 4. Install the frontend (one time)

```bat
cd /d C:\VAANI-AI\frontend
npm install
```

---

## 5. Run the app

### Option A: one click

Double-click **`Start_Vaani_AI.bat`** in the project folder. It:

1. opens a "Vaani AI - Backend" window (uses `backend\venv` automatically),
2. opens a "Vaani AI - Frontend" window,
3. waits until both are ready (the first start can take a minute while models load),
4. opens `http://127.0.0.1:5173` in Chrome, or in your default browser if Chrome isn't installed.

To stop the app, close the two server windows.

### Option B: manually (useful for seeing errors)

Terminal 1 (backend):

```bat
cd /d C:\VAANI-AI\backend
venv\Scripts\python main.py
```

Wait for `Uvicorn running on http://127.0.0.1:8000`.

Terminal 2 (frontend):

```bat
cd /d C:\VAANI-AI\frontend
npm run dev
```

Then open **http://127.0.0.1:5173** in the browser.

---

## 6. Check that it works

1. Open **http://127.0.0.1:8000/api/health**. You should see `"status": "ready"` and `"bitrates": [2, 4, 8, 16]`.
2. In the app, upload a WAV clip of **1–30 seconds**, pick a bitrate and click **Compress and reconstruct**. You should get playable audio, a `.vai` download and statistics.
3. Optional automated test (needs the backend running and `dataset\test\hindi\hindi_00006.wav`):

```bat
cd /d C:\VAANI-AI\backend
venv\Scripts\python test_final.py
```

It should end with `Passed: 4/4`.

API documentation is at **http://127.0.0.1:8000/docs**.

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `'py'` / `'python'` is not recognized | Python is not on PATH. Re-run the Python installer, choose **Modify**, tick **Add Python to environment variables**, then open a **new** Command Prompt. |
| `'npm'` is not recognized | Install Node.js, then open a **new** Command Prompt. |
| `pip` says *No matching distribution found for torch==...* | You are probably on a different Python version. Delete the `venv` folder and recreate it with Python 3.13 (step 3). |
| PowerShell blocks `Activate.ps1` ("running scripts is disabled") | Use Command Prompt instead, or call `venv\Scripts\python` directly as shown above. No activation is needed. |
| Health page shows fewer than 4 bitrates | A model file is missing. Check that each `backend\checkpoints\<folder>\model.pth` exists (see section 2). |
| *"A required model file is missing on the server"* | Same as above. |
| First compression is slow or fails with a download / Hugging Face error | `backend\pretrained_models\hifigan` is missing, so the vocoder is being downloaded. Connect to the internet once, or copy that folder from the original PC. |
| `Start_Vaani_AI.bat` keeps "Waiting for the servers…" | Look at the **Backend** window for a Python error (usually a missing package or model). Fix it, close the windows and start again. |
| *"Audio must be between 1 and 30 seconds"* | Trim the recording. Only 1–30 s clips are supported. |
| *"This recording requires X kbps, which exceeds the selected budget"* | Expected for some very short clips at a strict budget. Try a slightly longer clip or a higher bitrate. |
| *"Another recording is processing"* (error 429) | Only one job runs at a time. Wait for the current one to finish. |
| Microphone button does nothing | Allow microphone access in the browser (lock icon in the address bar). Use `http://127.0.0.1:5173` or `http://localhost:5173`; browsers block the mic on other addresses. |
| Port 8000 or 5173 already in use | Close other programs using it, or restart the PC. To find the program: `netstat -ano | findstr :8000` |
| Frontend loads but says the backend is unavailable | The backend window must be running. Open http://127.0.0.1:8000/api/health to check. |
| `.vai` file "was encoded with a different model" | `.vai` files only decode with the exact checkpoints that created them. Use the same `checkpoints` folder as the PC that made the file. |

---

## 8. Optional: retraining the models

Retraining needs the full `dataset\` folder (`dataset\{train,validation,test}\{hindi,english}\*.wav`, 16 kHz mono WAV). It runs on the CPU and takes hours. Each script writes to a **new** folder and refuses to overwrite an existing one:

```bat
cd /d C:\VAANI-AI\backend
venv\Scripts\python train_3ch.py --epochs 10 --output checkpoints\my_3ch_run
```

Add `--limit 512 --epochs 2` for a quick smoke test. To use a new model in the app, replace the `model.pth` in the matching `checkpoints\...` folder. Note that older `.vai` files will then no longer decode.

---

## 9. Notes for this shared copy

- **Portable paths:** three backend files (`codec_8kbps.py`, `codec_8kbps_fallback.py`, `codec_16kbps.py`) used to point at the fixed folder `E:/VAANI-AI`. On any other PC, the 8 and 16 kbps modes would silently disappear. They now find the project folder relative to their own location:

  ```python
  PROJECT = Path(__file__).resolve().parent.parent
  ```

  The project therefore works from any drive or folder. No other file contains a hard-coded drive path.
- **Which docs are current:** `README.md` and this file describe the current version. `PROJECT_EXPLANATION.md`, `CODE_WALKTHROUGH.md`, `VERIFICATION.md` and `PROGRESS_REPORT.md` describe an older "V3" version (`main_v3.py`, VAI3 format) whose files are no longer in the project.
- **Local only:** the server listens on `127.0.0.1` only. It is not built to be exposed on a network or the internet.

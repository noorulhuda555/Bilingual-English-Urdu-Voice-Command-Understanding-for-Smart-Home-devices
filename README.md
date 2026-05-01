# Bilingual English–Urdu Voice Command Understanding (Smart Home)

## Prerequisites
- **Python 3.10+** installed
- **pip** available (`python -m pip --version`)

## Setup (Windows)

### 1) Create a virtual environment
From the project root:

```powershell
python -m venv .venv
```

### 2) Activate the environment

#### PowerShell
```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once (then try activation again):

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

#### Command Prompt (cmd) / “Terminal” using cmd
```bat
.\.venv\Scripts\activate.bat
```

### 3) Install required packages
With the environment activated:

```powershell
python -m pip install --upgrade pip
pip install numpy rapidfuzz transformers sentence-transformers openai-whisper torch
```

#### Optional: microphone recording dependencies
If you use `record_from_mic()` in `asr.py`, install:

```powershell
pip install sounddevice scipy
```

#### Note: FFmpeg may be required for Whisper
Whisper may require **FFmpeg** to load/convert some audio formats. If you get audio decoding errors, install FFmpeg and ensure it’s on your PATH.

## Verify installation (optional)
```powershell
python -c "import sys; print(sys.executable)"
```

## Deactivate
```powershell
deactivate
```

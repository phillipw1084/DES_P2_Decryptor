# DES CUDA Search Tool

This repo is being streamlined into a small Python + Qt front end with a CUDA backend for NVIDIA GPUs.

## Layout

- `main.py` - Qt GUI, GPU enumeration, job preview, progress, and stop/start control
- `main_window.ui` - editable Qt Designer layout for the GUI
- `gpu_search.cu` - CUDA backend and DES search kernel
- `build_gpu_search.bat` - builds `libgpu_search.dll` and `libgpu_search.lib`
- `build_exe.bat` - packages the Python app into `dist\main.exe`

## Build Flow

1. Run `build_gpu_search.bat`.
2. Run `build_exe.bat`.

The CUDA build script will try to locate the Visual Studio C++ toolchain automatically. If that fails, open a Visual Studio Developer Command Prompt and rerun it.

`build_exe.bat` will try `py -3` first, then `python`.

## Target GPUs

- NVIDIA RTX 3070, `sm_86`
- NVIDIA RTX 4070, `sm_89`

## Notes

- The Python side uses PySide6 for the GUI.
- GPU enumeration prefers NVML when available.
- The backend is built as a DLL so the Python app can load it with `ctypes`.
- The search inputs are 8-byte hex values.
- The backend generates proper odd-parity DES keys from the search index before testing.
- The GUI compare-block selector chooses which OFB keystream block is matched against the target keystream.

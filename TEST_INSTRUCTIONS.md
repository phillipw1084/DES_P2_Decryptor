# DES CUDA Search Tool - Test Notes

## Build

1. Run `build_gpu_search.bat`.
2. Run `build_exe.bat`.

If the CUDA build script cannot find the Visual Studio compiler automatically, open a Visual Studio Developer Command Prompt and rerun it.

## Quick Validation

1. Launch `main.py` in development mode or run `dist\main.exe` after packaging.
2. Confirm the GPU table lists your NVIDIA devices.
3. Enter:
   - IV: `0000000000000000`
   - Keystream: `0000000000000000`
   - Mask: `FFFFFFFFFFFFFFFF`
4. Pick a compare block from the dropdown.
5. Leave the search range at the defaults or reduce it for a quick test.
6. Start the search and confirm progress updates and stop behavior.

## Expected Flow

- Python handles the GUI, device list, and status updates.
- CUDA handles the DES key search work.
- The backend generates odd-parity DES keys from the search index before comparing OFB keystream blocks.
- The search stops when a matching key is found or the user presses Stop.

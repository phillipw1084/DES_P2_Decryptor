import ctypes
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import QFile, QIODevice, QRegularExpression, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QRegularExpressionValidator
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QComboBox,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


APP_TITLE = "DES CUDA Search Tool"
NO_KEY_FOUND = 0xFFFFFFFFFFFFFFFF
DEFAULT_MASK = "FFFFFFFFFFFFFFFF"
DEFAULT_START_KEY = "0000000000000000"
DEFAULT_END_KEY = "FFFFFFFFFFFFFFFF"
MAX_COMPARE_BLOCK = 18
LOG_FILE = "runtime_log.txt"
FOUND_KEYS_FILE = "found_keys.txt"


def _safe_int(text, base=16):
    try:
        return int(text, base)
    except Exception:
        return None


def _des_key_bytes_to_index(key_bytes):
    index = 0
    for byte in key_bytes:
        index = (index << 7) | ((byte >> 1) & 0x7F)
    return index


def _resource_path(filename):
    base_path = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base_path / filename


class CUDADeviceManager:
    def __init__(self):
        self.has_cuda = False
        self.error_message = ""
        self.devices = []
        self.nvml = None
        self.probe_method = "none"
        self._init_nvml()
        self._detect_devices()

    def _init_nvml(self):
        nvml = None

        try:
            import pynvml as nvml
        except Exception:
            try:
                import nvidia_ml_py as nvml
            except Exception:
                nvml = None

        if nvml is None:
            return

        try:
            nvml.nvmlInit()
            self.nvml = nvml
            self.probe_method = "NVML"
        except Exception as exc:
            self.nvml = None
            self.error_message = f"NVML init failed: {exc}"

    def _detect_devices(self):
        self.devices = []

        if self.nvml is None:
            return

        try:
            count = self.nvml.nvmlDeviceGetCount()
            if count <= 0:
                self.error_message = "No NVIDIA GPUs found"
                return

            self.has_cuda = True
            for i in range(count):
                handle = self.nvml.nvmlDeviceGetHandleByIndex(i)
                name = self.nvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8", errors="ignore")
                mem = self.nvml.nvmlDeviceGetMemoryInfo(handle)

                try:
                    major, minor = self.nvml.nvmlDeviceGetCudaComputeCapability(handle)
                    compute_capability = f"{major}.{minor}"
                except Exception:
                    compute_capability = "N/A"

                try:
                    multiprocessor_count = self.nvml.nvmlDeviceGetMultiProcessorCount(handle)
                except Exception:
                    multiprocessor_count = 0

                try:
                    clock_rate = self.nvml.nvmlDeviceGetClockInfo(handle, self.nvml.NVML_CLOCK_GRAPHICS)
                except Exception:
                    clock_rate = 0

                supported = self._is_supported_device(name, compute_capability)
                self.devices.append(
                    {
                        "index": i,
                        "name": name,
                        "compute_capability": compute_capability,
                        "total_memory": mem.total,
                        "clock_rate": clock_rate,
                        "multiprocessor_count": multiprocessor_count,
                        "speed_estimate": self._estimate_name_speed(name, compute_capability),
                        "supported": supported,
                    }
                )
        except Exception as exc:
            self.error_message = f"NVML detection failed: {exc}"
            self.devices = []
            self.has_cuda = False

    def _is_supported_device(self, name, compute_capability):
        lower = (name or "").lower()
        if "3070" in lower or "4070" in lower:
            return True

        try:
            if "." in compute_capability:
                major_s, minor_s = compute_capability.split(".", 1)
                major = int(major_s)
                minor = int(minor_s)
            else:
                major = int(compute_capability)
                minor = 0
        except Exception:
            return False

        return major == 8 and minor in (6, 9)

    def _estimate_name_speed(self, name, compute_capability):
        lower = (name or "").lower()
        if "4070 super" in lower or "4070 ti super" in lower:
            return 520_000_000
        if "4070 ti" in lower:
            return 500_000_000
        if "4070" in lower:
            return 490_000_000
        if "3070 ti" in lower:
            return 320_000_000
        if "3070" in lower:
            return 300_000_000
        if "3080" in lower or "3090" in lower:
            return 520_000_000

        major = 0
        try:
            if "." in compute_capability:
                major = int(compute_capability.split(".", 1)[0])
            else:
                major = int(compute_capability)
        except Exception:
            major = 0

        if major >= 9:
            return 520_000_000
        if major >= 8:
            return 450_000_000
        if major >= 7:
            return 300_000_000
        if major >= 6:
            return 180_000_000
        return 90_000_000

    def get_devices(self):
        return list(self.devices)

    def get_runtime_stats(self):
        if self.nvml is None or not self.devices:
            return {}

        stats = {}
        for device in self.devices:
            try:
                handle = self.nvml.nvmlDeviceGetHandleByIndex(device["index"])
            except Exception:
                stats[device["index"]] = {}
                continue

            mem = None
            util = None
            temp = None
            clock = None

            try:
                mem = self.nvml.nvmlDeviceGetMemoryInfo(handle)
            except Exception:
                pass

            try:
                util = self.nvml.nvmlDeviceGetUtilizationRates(handle)
            except Exception:
                pass

            try:
                temp = self.nvml.nvmlDeviceGetTemperature(handle, self.nvml.NVML_TEMPERATURE_GPU)
            except Exception:
                pass

            try:
                clock = self.nvml.nvmlDeviceGetClockInfo(handle, self.nvml.NVML_CLOCK_GRAPHICS)
            except Exception:
                try:
                    clock = self.nvml.nvmlDeviceGetClockInfo(handle, self.nvml.NVML_CLOCK_SM)
                except Exception:
                    clock = None

            stats[device["index"]] = {
                "memory_used": mem.used if mem else 0,
                "memory_total": mem.total if mem else 0,
                "gpu_util": util.gpu if util else 0,
                "memory_util": util.memory if util else 0,
                "temperature": temp,
                "graphics_clock": clock,
            }

        return stats

    def estimate_device_speed(self, gpu_idx):
        device = next((d for d in self.devices if d["index"] == gpu_idx), None)
        if device is None:
            return 0
        if device.get("speed_estimate", 0) > 0:
            return device["speed_estimate"]
        return self._estimate_name_speed(device.get("name", ""), device.get("compute_capability", "0.0"))


class NativeGPUWorker:
    def __init__(self):
        self.lib_name = "libgpu_search.dll" if os.name == "nt" else "libgpu_search.so"
        self.app_dir = self._resolve_app_dir()
        self.lib_path = self._resolve_library_path()
        self.loaded_path = None
        self.available = False
        self.error = None
        self.lib = None
        self._stop_flag_ref = None
        self._progress_callback_ref = None
        self._device_weights_ref = None
        self.ProgressCallbackType = ctypes.CFUNCTYPE(
            None,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
        )
        self._load_library()

    def _resolve_app_dir(self):
        if getattr(sys, "frozen", False):
            return Path(sys.executable).resolve().parent
        return Path(__file__).resolve().parent

    def _resolve_library_path(self):
        search_dirs = []
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            search_dirs.append(Path(meipass))
        search_dirs.append(self.app_dir)

        for directory in search_dirs:
            candidate = directory / self.lib_name
            if candidate.exists():
                return candidate
        return self.app_dir / self.lib_name

    def _try_build_library(self):
        build_script_name = "build_gpu_search.bat" if os.name == "nt" else "build_gpu_search.sh"
        build_script = self.app_dir / build_script_name
        if not build_script.exists():
            self.error = f"GPU backend build script missing: {build_script}"
            return False

        if shutil.which("nvcc") is None:
            self.error = "nvcc not found; install the CUDA toolkit to build the backend."
            return False

        try:
            shell_mode = os.name == "nt"
            completed = subprocess.run(
                str(build_script) if shell_mode else [str(build_script)],
                cwd=str(build_script.parent),
                check=True,
                capture_output=True,
                text=True,
                shell=shell_mode,
            )
            if completed.returncode == 0 and self.lib_path.exists():
                return True
            self.error = f"Build finished but {self.lib_path} is missing."
            return False
        except subprocess.CalledProcessError as exc:
            text = exc.stderr.strip() if exc.stderr else exc.stdout.strip()
            self.error = f"Failed to build native GPU backend: {text}"
            return False
        except Exception as exc:
            self.error = f"Unexpected error building native backend: {exc}"
            return False

    def _load_library(self):
        if not self.lib_path.exists():
            if getattr(sys, "frozen", False):
                self.error = f"Native GPU backend not found: {self.lib_path}"
                return
            if not self._try_build_library():
                return

        try:
            self.loaded_path = str(self.lib_path.resolve())
            self.lib = ctypes.CDLL(str(self.lib_path))
            self.lib.initialize_gpu_search.restype = ctypes.c_bool
            self.lib.initialize_gpu_search.argtypes = []
            self.lib.get_gpu_search_error.restype = ctypes.c_char_p
            self.lib.get_gpu_search_error.argtypes = []
            self.lib.get_gpu_device_count.restype = ctypes.c_int
            self.lib.get_gpu_device_count.argtypes = []
            self.lib.get_device_launch_config.restype = ctypes.c_bool
            self.lib.get_device_launch_config.argtypes = [
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            self.lib.run_search.restype = ctypes.c_uint64
            self.lib.run_search.argtypes = [
                ctypes.POINTER(ctypes.c_ubyte), ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_ubyte), ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_ubyte), ctypes.c_uint32,
                ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint32,
                ctypes.c_uint32,
                self.ProgressCallbackType,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ]

            initialized = bool(self.lib.initialize_gpu_search())
            err = self.lib.get_gpu_search_error()
            if err:
                self.error = err.decode("utf-8", errors="replace")
            elif not initialized:
                self.error = "Native GPU backend failed to initialize"
            self.available = initialized
        except Exception as exc:
            self.error = str(exc)
            self.lib = None
            self.available = False

    def run_self_test(self, gpu_indices):
        if not self.available or self.lib is None:
            return False, self.error or "Native GPU backend unavailable"

        selected = [idx for idx in (gpu_indices or []) if isinstance(idx, int) and idx >= 0]
        if not selected:
            selected = [0]

        try:
            iv = bytes.fromhex("1234567812345678")
            keystream = bytes.fromhex("4A438AC15D8074B5")
            mask = bytes.fromhex("FFFFFFFFFFFFFFFF")
            noop_callback = self.ProgressCallbackType(lambda *_args: None)
            result = self.run_search(
                iv,
                keystream,
                mask,
                0,
                0,
                1,
                selected,
                progress_callback=noop_callback,
                device_weights=None,
                stop_flag=False,
            )
        except Exception as exc:
            return False, f"Self-test execution failed: {exc}"

        expected = 0x0101010101010101
        if result != expected:
            backend_error = self.get_last_error()
            if backend_error:
                return False, f"Self-test failed: expected {expected:016X}, got {result:016X}. Backend error: {backend_error}"
            return False, f"Self-test failed: expected {expected:016X}, got {result:016X}"

        return True, f"Self-test passed: expected {expected:016X}, got {result:016X}"

    def get_device_count(self):
        if not self.available or self.lib is None:
            return 0
        return int(self.lib.get_gpu_device_count())

    def get_launch_config(self, device_index):
        if not self.available or self.lib is None:
            return None

        block_threads = ctypes.c_uint32(0)
        launch_size = ctypes.c_uint64(0)
        shared_bytes = ctypes.c_uint64(0)
        ok = bool(
            self.lib.get_device_launch_config(
                ctypes.c_int(device_index),
                ctypes.byref(block_threads),
                ctypes.byref(launch_size),
                ctypes.byref(shared_bytes),
            )
        )
        if not ok:
            return None
        return {
            "block_threads": block_threads.value,
            "max_launch_keys": launch_size.value,
            "shared_bytes": shared_bytes.value,
        }

    def _build_gpu_mask(self, gpu_indices):
        mask = 0
        for gpu_idx in gpu_indices:
            if isinstance(gpu_idx, int) and 0 <= gpu_idx < 32:
                mask |= 1 << gpu_idx
        return mask

    def run_search(
        self,
        iv,
        keystream,
        mask,
        start_key,
        end_key,
        compare_block,
        gpu_indices,
        progress_callback=None,
        device_weights=None,
        stop_flag=False,
    ):
        if not self.available or self.lib is None:
            raise RuntimeError(self.error or "Native GPU backend unavailable")

        if end_key < start_key:
            raise ValueError("End key must be greater than or equal to start key")
        if len(iv) != 8 or len(keystream) != 8 or len(mask) != 8:
            raise ValueError("IV, keystream, and mask must be exactly 8 bytes each")
        if compare_block < 1:
            compare_block = 1
        if compare_block > MAX_COMPARE_BLOCK:
            compare_block = MAX_COMPARE_BLOCK

        gpu_mask = self._build_gpu_mask(gpu_indices)
        if gpu_mask == 0:
            raise ValueError("No GPUs selected")

        num_keys = end_key - start_key + 1
        iv_buf = (ctypes.c_ubyte * 8)(*iv)
        ks_buf = (ctypes.c_ubyte * 8)(*keystream)
        mask_buf = (ctypes.c_ubyte * 8)(*mask)

        callback_ptr = None
        if progress_callback is not None:
            callback_ptr = self.ProgressCallbackType(progress_callback)
            self._progress_callback_ref = callback_ptr
        else:
            self._progress_callback_ref = None

        stop_ptr = ctypes.POINTER(ctypes.c_int)()
        self._stop_flag_ref = None
        if stop_flag:
            stop_flag_value = ctypes.c_int(0)
            stop_ptr = ctypes.pointer(stop_flag_value)
            self._stop_flag_ref = stop_flag_value

        weights_ptr = ctypes.POINTER(ctypes.c_double)()
        weight_count = ctypes.c_int(0)
        self._device_weights_ref = None
        if device_weights:
            weights = (ctypes.c_double * len(device_weights))(*device_weights)
            weights_ptr = weights
            weight_count = ctypes.c_int(len(device_weights))
            self._device_weights_ref = weights

        return int(
            self.lib.run_search(
                iv_buf,
                ctypes.c_uint32(8),
                ks_buf,
                ctypes.c_uint32(8),
                mask_buf,
                ctypes.c_uint32(8),
                ctypes.c_uint64(start_key),
                ctypes.c_uint64(num_keys),
                ctypes.c_uint32(compare_block),
                ctypes.c_uint32(gpu_mask),
                callback_ptr,
                stop_ptr,
                weights_ptr,
                weight_count,
            )
        )

    def request_stop(self):
        if self._stop_flag_ref is not None:
            self._stop_flag_ref.value = 1

    def get_last_error(self):
        if self.lib is None:
            return self.error
        try:
            err = self.lib.get_gpu_search_error()
            if err:
                text = err.decode("utf-8", errors="replace").strip()
                return text or None
        except Exception:
            pass
        return None


class MainWindow(QMainWindow):
    ui_callback_requested = Signal(object)

    GPU_STATUS_STOPPED = "STOPPED"
    GPU_STATUS_RUNNING = "RUNNING"
    GPU_STATUS_DISABLED = "DISABLED"
    GPU_STATUS_UNSUPPORTED = "UNSUPPORTED"

    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1180, 860)

        self.device_manager = None
        self.native_worker = None
        self.native_backend_error = None
        self._gpu_devices = []
        self._search_thread = None
        self._search_running = False
        self._stop_requested = False
        self._compare_block = 1
        self._startup_diagnostic_done = False
        self._progress_lock = threading.Lock()
        self._progress_state = {
            "start_time": 0.0,
            "total_keys": 0,
            "global_processed": 0,
            "device_progress": {},
        }
        self._ui_root = None
        self.ui_callback_requested.connect(self._execute_ui_callback)

        self._build_ui()
        self._init_native_worker()
        self.refresh_gpu_list()
        self._start_timer()

    def _build_ui(self):
        ui_path = _resource_path("main_window.ui")
        if not ui_path.exists():
            raise FileNotFoundError(f"UI file missing: {ui_path}")

        loader = QUiLoader()
        ui_file = QFile(str(ui_path))
        if not ui_file.open(QIODevice.ReadOnly):
            raise RuntimeError(f"Unable to open UI file: {ui_path}")

        try:
            loaded = loader.load(ui_file, None)
        finally:
            ui_file.close()

        if loaded is None:
            raise RuntimeError(f"Failed to load UI file: {ui_path}")

        self._ui_root = loaded
        if isinstance(loaded, QMainWindow):
            self.setMinimumSize(max(loaded.minimumWidth(), 900), max(loaded.minimumHeight(), 750))
            self.resize(loaded.size())
            central_widget = loaded.centralWidget()
            if central_widget is not None:
                self.setCentralWidget(central_widget)
            status_bar = loaded.statusBar()
            if status_bar is not None:
                self.setStatusBar(status_bar)
        elif isinstance(loaded, QWidget):
            self.setMinimumSize(max(loaded.minimumWidth(), 900), max(loaded.minimumHeight(), 750))
            self.resize(loaded.size())
            self.setCentralWidget(loaded)
        else:
            raise RuntimeError(f"Unsupported UI root widget: {type(loaded)!r}")

        self.header_title = self.findChild(QLabel, "headerTitle")
        self.header_subtitle = self.findChild(QLabel, "headerSubtitle")
        self.iv_input = self.findChild(QLineEdit, "ivInput")
        self.keystream_input = self.findChild(QLineEdit, "keystreamInput")
        self.mask_input = self.findChild(QLineEdit, "maskInput")
        self.start_key_input = self.findChild(QLineEdit, "startKeyInput")
        self.end_key_input = self.findChild(QLineEdit, "endKeyInput")
        self.block_combo = self.findChild(QComboBox, "blockCombo")
        self.preview_view = self.findChild(QTextEdit, "jobPreview")
        self.device_table = self.findChild(QTableWidget, "deviceTable")
        self.note_label = self.findChild(QLabel, "noteLabel")
        self.clear_button = self.findChild(QPushButton, "clearButton")
        self.start_button = self.findChild(QPushButton, "startButton")
        self.stop_button = self.findChild(QPushButton, "stopButton")
        self.progress_bar = self.findChild(QProgressBar, "progressBar")
        self.eta_label = self.findChild(QLabel, "etaLabel")

        required_widgets = {
            "headerTitle": self.header_title,
            "headerSubtitle": self.header_subtitle,
            "ivInput": self.iv_input,
            "keystreamInput": self.keystream_input,
            "maskInput": self.mask_input,
            "startKeyInput": self.start_key_input,
            "endKeyInput": self.end_key_input,
            "blockCombo": self.block_combo,
            "jobPreview": self.preview_view,
            "deviceTable": self.device_table,
            "noteLabel": self.note_label,
            "clearButton": self.clear_button,
            "startButton": self.start_button,
            "stopButton": self.stop_button,
            "progressBar": self.progress_bar,
        }
        missing = [name for name, widget in required_widgets.items() if widget is None]
        if missing:
            raise RuntimeError("UI file is missing required widgets: " + ", ".join(missing))

        self.mask_input.setText(DEFAULT_MASK)
        self.start_key_input.setText(DEFAULT_START_KEY)
        self.end_key_input.setText(DEFAULT_END_KEY)
        if self.block_combo.count() > 0:
            self.block_combo.setCurrentIndex(0)
        if self.block_combo.count() < MAX_COMPARE_BLOCK:
            existing = {self.block_combo.itemText(i).strip() for i in range(self.block_combo.count())}
            for block_num in range(1, MAX_COMPARE_BLOCK + 1):
                text = str(block_num)
                if text not in existing:
                    self.block_combo.addItem(text)
        self._note_prefix = "8-byte inputs only. Start/end keys are converted to proper DES parity before testing."
        self._note_lines = [self._note_prefix]
        self._refresh_note_label()

        self.device_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.device_table.setSelectionMode(QTableWidget.NoSelection)
        self.device_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.device_table.verticalHeader().setVisible(False)
        header = self.device_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setSectionResizeMode(3, QHeaderView.Fixed)
        header.setSectionResizeMode(4, QHeaderView.Fixed)
        
        self.device_table.setColumnWidth(3, 100)
        self.device_table.setColumnWidth(4, 120)

        hex_validator = QRegularExpressionValidator(QRegularExpression(r"[0-9A-Fa-f]*"))
        for widget in (self.iv_input, self.keystream_input, self.mask_input, self.start_key_input, self.end_key_input):
            widget.setValidator(hex_validator)
            widget.textChanged.connect(lambda _text, w=widget: self._auto_uppercase_hex(w))
            widget.textChanged.connect(self.update_job_preview)

        self.block_combo.currentIndexChanged.connect(self.update_job_preview)
        self.clear_button.clicked.connect(self.clear_inputs)
        self.start_button.clicked.connect(self.start_search)
        self.stop_button.clicked.connect(self.stop_search)

        if self.progress_bar is not None:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.progress_bar.setTextVisible(True)
            self.progress_bar.setFormat("%p% Searched")

        status_bar = self.statusBar()
        if self.eta_label is None:
            self.eta_label = QLabel("Time Remaining: --:--:--", self)
        status_bar.addPermanentWidget(self.eta_label)

    def _init_native_worker(self):
        try:
            self.native_worker = NativeGPUWorker()
            if self.native_worker is not None and not self.native_worker.available:
                self.native_backend_error = self.native_worker.error
        except Exception as exc:
            self.native_worker = None
            self.native_backend_error = str(exc)
        self._update_backend_label()

    def _start_timer(self):
        self.runtime_timer = QTimer(self)
        self.runtime_timer.setInterval(1000)
        self.runtime_timer.timeout.connect(self._refresh_runtime_stats)
        self.runtime_timer.start()

    def _update_backend_label(self):
        return

    def _append_log(self, text):
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as fh:
                fh.write(text + "\n")
        except Exception:
            pass
        self._note_lines.append(text)
        if len(self._note_lines) > 8:
            self._note_lines = [self._note_prefix] + self._note_lines[-7:]
        self._refresh_note_label()

    def _refresh_note_label(self):
        if self.note_label is not None:
            self.note_label.setText("\n".join(self._note_lines))

    def _append_found_key_log(self, text):
        try:
            with open(FOUND_KEYS_FILE, "a", encoding="utf-8") as fh:
                fh.write(text + "\n")
        except Exception:
            pass

    def _auto_uppercase_hex(self, widget):
        if widget is None:
            return
        text = widget.text()
        upper = text.upper()
        if text == upper:
            return
        cursor = widget.cursorPosition()
        widget.blockSignals(True)
        widget.setText(upper)
        widget.setCursorPosition(min(cursor, len(upper)))
        widget.blockSignals(False)

    def _hex_to_bytes(self, text):
        cleaned = "".join(ch for ch in (text or "").upper() if ch in "0123456789ABCDEF")
        if len(cleaned) % 2:
            cleaned = cleaned[:-1]
        if not cleaned:
            return b""
        try:
            return bytes.fromhex(cleaned)
        except Exception:
            return b""

    def _parse_key_input(self, widget, max_hex_chars):
        if widget is None:
            return None
        text = widget.text().strip()
        if not text:
            return None
        if len(text) > max_hex_chars:
            return None
        value = _safe_int(text, 16)
        if value is None:
            return None
        if value > ((1 << (max_hex_chars * 4)) - 1):
            return None
        return value

    def _parse_des_key_index(self, widget):
        key_bytes = self._hex_to_bytes(widget.text() if widget is not None else "")
        if len(key_bytes) != 8:
            return None
        return _des_key_bytes_to_index(key_bytes)

    def _device_count_from_backend(self):
        if self.native_worker and self.native_worker.available:
            try:
                return max(0, self.native_worker.get_device_count())
            except Exception:
                return 0
        return 0

    def refresh_gpu_list(self):
        self.device_manager = CUDADeviceManager()
        self.device_table.setRowCount(0)
        self._gpu_devices = []

        devices = []
        if self.device_manager.has_cuda:
            devices = self.device_manager.get_devices()
        else:
            count = self._device_count_from_backend()
            for i in range(count):
                devices.append(
                    {
                        "index": i,
                        "name": f"CUDA GPU {i}",
                        "compute_capability": "unknown",
                        "clock_rate": 0,
                        "multiprocessor_count": 0,
                        "speed_estimate": 250_000_000,
                        "supported": True,
                    }
                )

        if not devices:
            self.device_table.setRowCount(1)
            values = ["", "No CUDA GPUs detected", "Unavailable", self.GPU_STATUS_UNSUPPORTED, "0 keys/s"]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setFlags(Qt.ItemIsEnabled)
                item.setTextAlignment(Qt.AlignCenter)
                self.device_table.setItem(0, col, item)
            self._append_log("No CUDA GPUs detected.")
            self._update_backend_label()
            self._update_start_state()
            self.update_job_preview()
            return

        for device in devices:
            device["supported"] = device.get("supported", True)
            if self.device_manager.has_cuda:
                device["gpu_config"] = self.native_worker.get_launch_config(device["index"]) if self.native_worker and self.native_worker.available else None
                device["estimated_speed"] = self.device_manager.estimate_device_speed(device["index"])
            else:
                device["gpu_config"] = self.native_worker.get_launch_config(device["index"]) if self.native_worker and self.native_worker.available else None
                device["estimated_speed"] = device.get("speed_estimate", 0)

        self._gpu_devices = devices
        self.device_table.setRowCount(len(devices))
        for row, device in enumerate(devices):
            self._populate_device_row(row, device)

        self._append_log(f"Loaded {len(devices)} CUDA device(s) using {self.device_manager.probe_method if self.device_manager else 'backend'} probe.")
        if self.native_backend_error and not (self.native_worker and self.native_worker.available):
            self._append_log(f"Native backend: {self.native_backend_error}")
        self._update_backend_label()
        self._update_start_state()
        self._run_startup_diagnostic()
        self.update_job_preview()

    def _run_startup_diagnostic(self):
        if self._startup_diagnostic_done:
            return
        self._startup_diagnostic_done = True

        if self.native_worker is None:
            self._append_log("Native backend: unavailable")
            return

        loaded_path = self.native_worker.loaded_path or str(self.native_worker.lib_path)
        self._append_log(f"Native backend DLL: {loaded_path}")

        if not self.native_worker.available:
            self._append_log(f"Native backend self-test skipped: {self.native_worker.error or 'backend unavailable'}")
            return

        selected_indices = self._selected_gpu_indices()
        if not selected_indices:
            selected_indices = [device["index"] for device in self._gpu_devices if device.get("supported", False)]

        ok, message = self.native_worker.run_self_test(selected_indices)
        self._append_log(f"Native backend self-test: {message}")
        if not ok:
            self.preview_view.setPlainText(message)

    def _populate_device_row(self, row, device):
        supported = bool(device.get("supported", False))

        checkbox = QCheckBox()
        checkbox.setChecked(supported)
        checkbox.setEnabled(supported)
        checkbox.toggled.connect(lambda checked, r=row: self._gpu_enabled_changed(r, checked))
        self.device_table.setCellWidget(row, 0, checkbox)

        name_item = QTableWidgetItem(device.get("name", f"GPU {row}"))
        name_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        name_item.setTextAlignment(Qt.AlignCenter)
        self.device_table.setItem(row, 1, name_item)

        specs_item = QTableWidgetItem(self._format_gpu_specs(device))
        specs_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        specs_item.setTextAlignment(Qt.AlignCenter)
        self.device_table.setItem(row, 2, specs_item)

        status_item = QTableWidgetItem(self.GPU_STATUS_STOPPED if supported else self.GPU_STATUS_UNSUPPORTED)
        status_item.setFlags(Qt.ItemIsEnabled)
        status_item.setTextAlignment(Qt.AlignCenter)
        self.device_table.setItem(row, 3, status_item)

        speed_item = QTableWidgetItem(self._format_gpu_speed(device.get("estimated_speed", 0)))
        speed_item.setFlags(Qt.ItemIsEnabled)
        speed_item.setTextAlignment(Qt.AlignCenter)
        self.device_table.setItem(row, 4, speed_item)

    def _format_gpu_specs(self, device, stats=None):
        stats = stats or {}

        def part(label, value, suffix=""):
            if value is None:
                return f"{label}: -"
            return f"{label}: {value}{suffix}"

        if stats:
            return " | ".join(
                [
                    part("Util", stats.get("gpu_util"), "%"),
                    part("Temp", stats.get("temperature"), "C"),
                    part("Core", stats.get("graphics_clock"), " MHz"),
                ]
            )

        core_clock = device.get("clock_rate", 0)
        if core_clock:
            core_clock = int(core_clock / 1000)
        else:
            core_clock = None
        return " | ".join([part("Util", None, "%"), part("Temp", None, "C"), part("Core", core_clock, " MHz")])

    def _format_gpu_speed(self, speed_kps):
        try:
            speed = float(speed_kps)
        except Exception:
            speed = 0.0
        if speed >= 1_000_000_000:
            return f"{speed / 1_000_000_000:.2f} Gkeys/s"
        if speed >= 1_000_000:
            return f"{speed / 1_000_000:.2f} Mkeys/s"
        if speed >= 1_000:
            return f"{speed / 1_000:.2f} Kkeys/s"
        return f"{speed:.0f} keys/s"

    def _format_eta(self, seconds):
        if seconds is None or seconds < 0:
            return "N/A"
        total = int(seconds + 0.5)
        hours = total // 3600
        minutes = (total % 3600) // 60
        secs = total % 60
        if hours:
            return f"{hours}h {minutes}m {secs}s"
        if minutes:
            return f"{minutes}m {secs}s"
        return f"{secs}s"

    def _selected_gpu_indices(self):
        selected = []
        for row, device in enumerate(self._gpu_devices):
            widget = self.device_table.cellWidget(row, 0)
            if not device.get("supported", False):
                continue
            if isinstance(widget, QCheckBox) and widget.isChecked():
                selected.append(device["index"])
        return selected

    def _combined_estimated_speed(self, selected_indices):
        total = 0.0
        for gpu_idx in selected_indices:
            device = next((d for d in self._gpu_devices if d["index"] == gpu_idx), None)
            if device is None:
                continue
            speed = float(device.get("estimated_speed", 0) or 0)
            if speed <= 0 and self.device_manager:
                speed = float(self.device_manager.estimate_device_speed(gpu_idx) or 0)
            total += max(speed, 1.0)
        return total

    def _parse_inputs(self):
        iv = self._hex_to_bytes(self.iv_input.text())
        keystream = self._hex_to_bytes(self.keystream_input.text())
        mask = self._hex_to_bytes(self.mask_input.text())
        start_key = self._parse_des_key_index(self.start_key_input)
        end_key = self._parse_des_key_index(self.end_key_input)
        compare_text = self.block_combo.currentText().strip() if self.block_combo is not None else ""
        compare_block = _safe_int(compare_text, 10) or 1

        if len(iv) != 8:
            return None, "IV must be exactly 16 hex characters (8 bytes)."
        if len(keystream) != 8:
            return None, "Keystream must be exactly 16 hex characters (8 bytes)."
        if len(mask) != 8:
            return None, "Mask must be exactly 16 hex characters (8 bytes)."
        if start_key is None or end_key is None:
            return None, "Start key and end key must be valid 16 hex digit values."
        if start_key > end_key:
            return None, "Start key must be less than or equal to end key."
        if compare_block < 1:
            compare_block = 1
        if compare_block > MAX_COMPARE_BLOCK:
            compare_block = MAX_COMPARE_BLOCK

        return {
            "iv": iv,
            "keystream": keystream,
            "mask": mask,
            "start_key": start_key,
            "end_key": end_key,
            "compare_block": compare_block,
        }, None

    def update_job_preview(self):
        params, error = self._parse_inputs()
        selected_indices = self._selected_gpu_indices()
        estimated_speed = self._combined_estimated_speed(selected_indices)
        if params and estimated_speed > 0:
            eta = self._format_eta((params["end_key"] - params["start_key"] + 1) / estimated_speed)
        else:
            eta = "N/A"

        lines = [
            "DES Job Preview",
            "----------------",
            f"Status        : {'ready' if error is None else error}",
            f"Range         : {self.start_key_input.text().strip() or DEFAULT_START_KEY} .. {self.end_key_input.text().strip() or DEFAULT_END_KEY}",
            f"IV            : {self.iv_input.text().strip() or '<empty>'}",
            f"Keystream     : {self.keystream_input.text().strip() or '<empty>'}",
            f"Mask          : {self.mask_input.text().strip() or '<empty>'}",
            f"Compare Block : {params['compare_block'] if params else (_safe_int(self.block_combo.currentText().strip(), 10) or 1)}",
            "Compare Rule  : OFB block X vs target keystream, mask applied byte-wise",
            f"Selected GPUs  : {selected_indices or 'none'}",
            f"ETA           : {eta}",
            f"Estimate      : {self._format_gpu_speed(estimated_speed)}",
        ]

        launch_lines = []
        for device in self._gpu_devices:
            if device["index"] not in selected_indices:
                continue
            config = device.get("gpu_config")
            if config:
                launch_lines.append(
                    f"GPU {device['index']}: {config['block_threads']}T, {config['max_launch_keys'] // (1024 * 1024)}M keys, {config['shared_bytes']}B shared"
                )

        if launch_lines:
            lines.append("")
            lines.append("Launch Config")
            lines.extend(launch_lines)

        self.preview_view.setPlainText("\n".join(lines))
        self._update_start_state()

    def _update_start_state(self):
        can_start = (
            not self._search_running
            and self.native_worker is not None
            and self.native_worker.available
            and bool(self._selected_gpu_indices())
        )
        self.start_button.setEnabled(can_start)
        self.stop_button.setEnabled(self._search_running)
        self.clear_button.setEnabled(not self._search_running)

    def _gpu_enabled_changed(self, row, enabled):
        if row < 0 or row >= len(self._gpu_devices):
            return
        self._gpu_devices[row]["enabled"] = bool(enabled)
        self._set_gpu_status(row, self.GPU_STATUS_STOPPED if enabled else self.GPU_STATUS_DISABLED, None)
        self.update_job_preview()

    def _set_gpu_status(self, row, status, speed_kps):
        if row < 0 or row >= self.device_table.rowCount():
            return
        status_item = self.device_table.item(row, 3)
        if status_item is not None and status is not None:
            status_item.setText(status)
        if speed_kps is not None:
            speed_item = self.device_table.item(row, 4)
            if speed_item is not None:
                speed_item.setText(self._format_gpu_speed(speed_kps))

    def _set_all_selected_status(self, status):
        for row, device in enumerate(self._gpu_devices):
            widget = self.device_table.cellWidget(row, 0)
            if isinstance(widget, QCheckBox) and widget.isChecked():
                self._set_gpu_status(row, status, None)

    def _refresh_runtime_stats(self):
        if self.device_manager and self.device_manager.has_cuda:
            stats = self.device_manager.get_runtime_stats()
            for row, device in enumerate(self._gpu_devices):
                item = self.device_table.item(row, 2)
                if item is not None:
                    item.setText(self._format_gpu_specs(device, stats.get(device["index"], {})))

        if self._search_running:
            self._refresh_progress_view()

    def _refresh_progress_view(self):
        with self._progress_lock:
            total_keys = int(self._progress_state.get("total_keys", 0))
            global_processed = int(self._progress_state.get("global_processed", 0))
            device_progress = dict(self._progress_state.get("device_progress", {}))
            start_time = float(self._progress_state.get("start_time", 0.0))

        if total_keys > 0:
            percent = int((min(global_processed, total_keys) / total_keys) * 100.0)
            self.progress_bar.setValue(percent)
            remaining = max(0, total_keys - global_processed)
            elapsed = max(time.time() - start_time, 0.001)
            speed = global_processed / elapsed
            self.eta_label.setText(f"Time Remaining: {self._format_eta(remaining / speed)}" if speed > 0 else "Time Remaining: --:--:--")
        else:
            self.progress_bar.setValue(0)
            self.eta_label.setText("Time Remaining: --:--:--")

        for device_idx, progress in device_progress.items():
            row = next((i for i, dev in enumerate(self._gpu_devices) if dev["index"] == device_idx), None)
            if row is None:
                continue
            processed = int(progress.get("processed", 0))
            total = int(progress.get("total", 0))
            speed = 0.0
            if start_time > 0:
                elapsed = max(time.time() - start_time, 0.001)
                speed = processed / elapsed
            self._set_gpu_status(row, self.GPU_STATUS_RUNNING, speed)

    @Slot(object)
    def _execute_ui_callback(self, callback):
        if callback is not None:
            callback()

    def _run_on_ui_thread(self, callback):
        if callback is None:
            return
        self.ui_callback_requested.emit(callback)

    def _progress_callback_factory(self, total_keys):
        def callback(device_index, device_processed, device_total, global_processed):
            with self._progress_lock:
                self._progress_state["global_processed"] = min(int(global_processed), int(total_keys))
                self._progress_state["device_progress"][int(device_index)] = {
                    "processed": min(int(device_processed), int(device_total)),
                    "total": int(device_total),
                }
            self._run_on_ui_thread(self._refresh_progress_view)

        return callback

    def start_search(self):
        if self._search_running:
            return

        params, error = self._parse_inputs()
        if error:
            QMessageBox.warning(self, "Inputs", error)
            return

        if self.native_worker is None or not self.native_worker.available:
            QMessageBox.warning(self, "Backend Unavailable", self.native_backend_error or "Native CUDA backend is unavailable.")
            return

        selected_indices = self._selected_gpu_indices()
        if not selected_indices:
            QMessageBox.warning(self, "No GPU Selected", "Select at least one supported GPU.")
            return

        total_keys = params["end_key"] - params["start_key"] + 1
        self._search_running = True
        self._stop_requested = False
        self._progress_state = {
            "start_time": time.time(),
            "total_keys": total_keys,
            "global_processed": 0,
            "device_progress": {},
        }
        self.progress_bar.setValue(0)
        self._update_start_state()
        self._set_all_selected_status(self.GPU_STATUS_RUNNING)
        self._append_log("Start DES CUDA search...")
        self._append_log(
            f"Launching search across {len(selected_indices)} GPU(s) for OFB block {params['compare_block']}..."
        )

        def worker():
            try:
                weights = []
                runtime_stats = self.device_manager.get_runtime_stats() if self.device_manager and self.device_manager.has_cuda else {}
                for gpu_idx in selected_indices:
                    device = next((d for d in self._gpu_devices if d["index"] == gpu_idx), None)
                    if device is None:
                        continue
                    weight = float(device.get("estimated_speed", 0) or 0)
                    if weight <= 0 and self.device_manager:
                        weight = float(self.device_manager.estimate_device_speed(gpu_idx) or 1.0)
                    util = runtime_stats.get(gpu_idx, {}).get("gpu_util")
                    if util is not None and util > 0:
                        weight *= max(0.75, min(float(util) / 100.0, 1.0))
                    weights.append(max(weight, 1.0))

                result = self.native_worker.run_search(
                    params["iv"],
                    params["keystream"],
                    params["mask"],
                    params["start_key"],
                    params["end_key"],
                    params["compare_block"],
                    selected_indices,
                    progress_callback=self._progress_callback_factory(total_keys),
                    device_weights=weights if weights else None,
                    stop_flag=True,
                )
            except Exception as exc:
                self._run_on_ui_thread(lambda: self._handle_search_error(str(exc)))
                return

            self._run_on_ui_thread(lambda: self._handle_search_complete(result, total_keys))

        self._search_thread = threading.Thread(target=worker, daemon=True)
        self._search_thread.start()

    def _handle_search_error(self, message):
        self._search_running = False
        self._set_all_selected_status(self.GPU_STATUS_STOPPED)
        self._update_start_state()
        self._search_thread = None
        self._append_log(f"Search failed: {message}")
        QMessageBox.critical(self, "GPU Search Failed", message)

    def _handle_search_complete(self, result, total_keys):
        self._search_running = False
        self._set_all_selected_status(self.GPU_STATUS_STOPPED)
        self._update_start_state()
        self._search_thread = None

        if self._stop_requested:
            self._append_log("Search stopped by user.")
            self.preview_view.setPlainText("Search stopped.")
            self.progress_bar.setValue(self._progress_percent(total_keys))
            self.eta_label.setText("Time Remaining: --:--:--")
            QMessageBox.information(self, "Search Stopped", "Search was stopped by the user.")
            return

        if result != NO_KEY_FOUND:
            key_text = f"{result:016X}"
            self._append_log(f"Key found: {key_text}")
            self._append_found_key_log(key_text)
            self.preview_view.setPlainText(f"Key found: {key_text}")
            self.progress_bar.setValue(100)
            self.eta_label.setText("Time Remaining: --:--:--")
            QMessageBox.information(self, "Key Found", f"Key found: {key_text}")
        else:
            backend_error = self.native_worker.get_last_error() if self.native_worker is not None else None
            if backend_error:
                self._append_log(f"Search failed: {backend_error}")
                self.preview_view.setPlainText(f"Search failed: {backend_error}")
                self.eta_label.setText("Time Remaining: --:--:--")
                QMessageBox.critical(self, "GPU Search Failed", backend_error)
                return

            self._append_log("Search complete: no matching key.")
            self.preview_view.setPlainText("Search complete: no matching key.")
            self.progress_bar.setValue(100)
            self.eta_label.setText("Time Remaining: --:--:--")
            QMessageBox.information(self, "No Match", "Search complete: no matching key.")

    def _progress_percent(self, total_keys):
        with self._progress_lock:
            processed = int(self._progress_state.get("global_processed", 0))
        if total_keys <= 0:
            return 0
        return int(min(processed, total_keys) * 100.0 / total_keys)

    def stop_search(self):
        if not self._search_running:
            return
        self._stop_requested = True
        if self.native_worker is not None:
            self.native_worker.request_stop()
        self._append_log("Stop requested.")

    def clear_inputs(self):
        if self._search_running:
            return
        self.iv_input.clear()
        self.keystream_input.clear()
        self.mask_input.setText(DEFAULT_MASK)
        self.start_key_input.setText(DEFAULT_START_KEY)
        self.end_key_input.setText(DEFAULT_END_KEY)
        if self.block_combo is not None:
            self.block_combo.setCurrentIndex(0)
        self.update_job_preview()

    def closeEvent(self, event):
        if self._search_running:
            self._stop_requested = True
            if self.native_worker is not None:
                self.native_worker.request_stop()
            if self._search_thread and self._search_thread.is_alive():
                self._search_thread.join(timeout=5.0)
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_TITLE)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

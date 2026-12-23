"""GPU-backed AI4Bharat IndicConformer ASR model adapter."""

import threading
from pathlib import Path

from .config import ASR_MODEL_ID, SAMPLE_RATE


class IndicConformerASR:
    """Load IndicConformer once and expose serialized local inference."""

    def __init__(self):
        import onnxruntime as ort
        import torch
        from transformers import AutoModel

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Install the GPU dependencies and NVIDIA driver.")
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime has no CUDA provider; refusing to load the model on CPU.")
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()

        self.torch = torch
        self.device = torch.device("cuda:0")
        self.model = AutoModel.from_pretrained(
            ASR_MODEL_ID,
            trust_remote_code=True,
            token=None,
        ).to(self.device)
        self.model.eval()

        # Keep the small complex-valued TorchScript frontend on CPU. The large
        # encoder and decoders remain ONNX sessions using CUDAExecutionProvider.
        self.model.d = torch.device("cpu")
        preprocessor = Path(self.model.config.ts_folder) / "assets" / "preprocessor.ts"
        self.model.models["preprocessor"] = torch.jit.load(
            str(preprocessor), map_location=self.model.d
        )
        for name, session in self.model.models.items():
            if name != "preprocessor" and session is not None:
                if "CUDAExecutionProvider" not in session.get_providers():
                    raise RuntimeError(f"IndicConformer component {name} did not load on CUDA.")

        self.inference_lock = threading.Lock()
        with torch.inference_mode(), self.inference_lock:
            self.model(torch.zeros((1, SAMPLE_RATE), device=self.device), "hi", "ctc")
            torch.cuda.synchronize(self.device)

        properties = torch.cuda.get_device_properties(self.device)
        self.device_name = properties.name
        self.vram_total_gb = round(properties.total_memory / (1024**3), 1)

    def decode(self, pcm: bytes, language: str) -> str:
        import numpy as np

        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        waveform = self.torch.from_numpy(audio).unsqueeze(0).to(self.device)
        with self.inference_lock, self.torch.inference_mode():
            output = self.model(waveform, language, "ctc")
            self.torch.cuda.synchronize(self.device)
        if isinstance(output, (tuple, list)):
            output = output[0]
        return output.strip() if isinstance(output, str) else str(output).strip()

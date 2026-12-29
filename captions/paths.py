"""Where the models live. Everything sits in one folder on D:."""
import os
from pathlib import Path

HOME = Path(os.environ.get("CALLCAPTIONS_HOME", r"D:\CallCaptions"))
SPEECH_MODEL = HOME / "models" / "qwen3-asr-0.6b-native"
TRANSLATION_MODEL = HOME / "models" / "hy-mt2-1.8b" / "Hy-MT2-1.8B-Q8_0.gguf"
SEPARATOR = HOME / "models" / "sepformer-whamr16k"
VOICE_MATCHER = HOME / "models" / "ecapa-voxceleb"
LLAMA_SERVER = HOME / "llama" / "llama-server.exe"
LOGS = HOME / "logs"

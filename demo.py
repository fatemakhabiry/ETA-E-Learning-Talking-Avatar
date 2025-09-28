
from TTS.api import TTS

from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import XttsAudioConfig, XttsArgs
from TTS.config.shared_configs import BaseDatasetConfig
from TTS.tts.models.xtts import Xtts, SpeakerManager
import os

summary_file_path = "summary.txt"

with open(summary_file_path, "r", encoding="utf-8") as f:
        summary = f.read().strip()

tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu= True)

# generate speech by cloning a voice using default settings
tts.tts_to_file(text=summary,
                file_path="C:\\Users\\Fatma PC\\xtts_gpu\\SadTalker\\inputs\\sound.wav",
                speaker_wav=["my_voice.wav"],
                language="en",
                split_sentences=True
                )
# TODO:
# Generating the audio to the file is slow(even on gpu, took 4 seconds to generate 5 second audio), probably need to optimized or use audio streaming

from MeloTTS.melo.api import TTS
from time import time


class TextToSpeech:
    def __init__(self):
        self.model: TTS | None = None
        self.speaker: str = "EN-Default"
        self.language: str = "EN"
        self.speed: float = 1.0
        self.device: str = "auto"
        self.is_initialized: bool = False

    def initialize(
        self,
        speaker: str = "default",
        language: str = "default",
        speed: float = 1.0,
        device: str = "default",
    ):
        if self.is_initialized:
            print("TTS is already intialized")
            return

        try:
            if speaker != "default":
                self.speaker = speaker
            if language != "default":
                self.language = language
            if device != "default":
                self.device = device
            self.speed = speed
            print("Initializing the TTS | Currently using defalut model")
            self.model = TTS(language=self.language, device=self.device)
            print("TTS initialized successfully")
            self.is_initialized = True
        except Exception as e:
            print(f"Error while loadind the TTS model: {e}")

    def run_tts(self, text: str):
        if not self.is_initialized:
            print("TTS not initialized, please initialize it first before using it.")

        print(f"Running tts for the following text: {text}")
        availible_speakers = self.model.hps.data.spk2id
        t1 = time()
        # Modify this later to work with temp files
        self.model.tts_to_file(
            text=text,
            speaker_id=availible_speakers[self.speaker],
            speed=self.speed,
            output_path="test.wav",
        )
        print(f"Audio file generated in {time()-t1}s")

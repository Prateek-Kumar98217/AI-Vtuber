from faster_whisper import WhisperModel
import torch


class TranscriptionManager:
    def __init__(self):
        self.model: WhisperModel | None = None
        self.is_initialized: bool = False
        self.device: str = "cuda" if torch.cuda.is_available() else "cpu"
        self.precision: str = "int8"

    def initialize(self, model: str, device: str = "auto", precision: str = "default"):
        if self.is_initialized:
            return
        try:
            if device != "auto":
                self.device = device
            if precision != "default":
                self.precision = precision
            print(
                f"Loading transcription model memeory: [{model} | {self.device} | {self.precision}]"
            )
            self.model = WhisperModel(
                model,
                device=self.device,
                compute_type=self.precision,
            )
            print("Transcription Manager initialized sucessfully")
            self.is_initialized = True
        except Exception as e:
            print(f"Error while loadind the transcription model: {e}")

    def transcribe(self, file_path: str):
        if not self.is_initialized:
            print("Transcription Manager is not intialized")
            return ""
        segments, info = self.model.transcribe(file_path)
        print(
            f"Language detected: {info.language} with probability: {info.language_probability} in {info.duration}s"
        )
        try:
            for segment in segments:
                print(
                    f"[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text)
                )
            transcription = "".join(segment.text for segment in segments).strip()
            return transcription
        except Exception as e:
            print(f"Error while generating transcript: {e.with_traceback()}")
            return ""

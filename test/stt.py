from faster_whisper import WhisperModel

model_size = "small"

model = WhisperModel(model_size, device="cuda", compute_type="int8")

print("[transcription start]")

segements, info = model.transcribe(audio="test.wav")

for segment in segements:
    print("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text))

print(f"[transcription end]")

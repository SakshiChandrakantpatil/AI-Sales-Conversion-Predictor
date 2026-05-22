import whisper

print("Loading Whisper Model...")

model = whisper.load_model("base")

print("Model Loaded")

print("Starting Transcription...")

result = model.transcribe(r"data/archive/call_recording_01.wav")

print("Transcription Completed")

text = result["text"]

print("\nTranscript:\n")
print(text)

with open("outputs/transcript.txt", "w", encoding="utf-8") as file:
    file.write(text)

print("\nTranscript Saved Successfully")
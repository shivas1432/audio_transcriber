# Audio to Lyrics Transcriber 🎵📝

A Python tool that converts audio files (including songs) into text/lyrics using AI transcription.

## ✨ Features

- Transcribe songs, podcasts, or any audio to text
- Supports multiple audio formats (MP3, WAV, M4A, FLAC)
- Uses OpenAI's Whisper for high-quality transcription
- Automatically handles long audio files by chunking
- Saves results as text or JSON files

## 🚀 Quick Start

### 1. Install Python
Download from [python.org](https://python.org/downloads/) 
**Important:** Check "Add Python to PATH" during installation

### 2. Install Required Packages
```bash
python -m pip install SpeechRecognition pydub openai-whisper librosa numpy
```

### 3. Install FFmpeg (for audio conversion)
- **Windows:** Download from [ffmpeg.org](https://ffmpeg.org/)
- **Mac:** `brew install ffmpeg`
- **Linux:** `sudo apt install ffmpeg`

### 4. Download the Files
- Save `audio_transcriber.py` (main code)
- Save `test.py` (simple test script)

### 5. Run It!
```bash
# Put your audio file in the same folder
# Update filename in test.py
python test.py
```

## 📁 File Structure
```
your_project/
├── audio_transcriber.py    # Main transcription code
├── test.py                 # Simple test script
├── your_song.mp3          # Your audio file
└── lyrics.txt             # Output (created automatically)
```

## 💡 Example Usage

```python
from audio_transcriber import AudioTranscriber

# Create transcriber
transcriber = AudioTranscriber()

# Transcribe audio
result = transcriber.transcribe_audio("my_song.mp3", method="whisper")

# Print lyrics
print(result['text'])

# Save to file
transcriber.save_transcription(result, "song_lyrics.txt")
```

## 🎯 Best Results Tips

- Use audio files with clear vocals
- Whisper method works best for songs with background music
- Longer processing time = better accuracy
- Works best with English, but supports many languages

## 🛠️ Troubleshooting

**"pip not recognized":** Use `python -m pip` instead of `pip`

**"FFmpeg not found":** Install FFmpeg and add to system PATH

**No text output:** Check if audio has clear vocals, try different audio file

**Import errors:** Make sure all packages are installed correctly

## 📝 Output Formats

- **Text file:** Clean lyrics/text only
- **JSON file:** Includes metadata, timestamps, and processing info

## 🔧 Advanced Options

- Choose Whisper model size: `"tiny"`, `"base"`, `"small"`, `"medium"`, `"large"`
- Set language manually: `language="en"` (English), `"es"` (Spanish), etc.
- Adjust chunk duration for long files
- Use different transcription engines

---

**Note:** This tool transcribes spoken/sung words from audio. Instrumental sections won't produce text output.
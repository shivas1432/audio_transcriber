import speech_recognition as sr
import pydub
from pydub import AudioSegment
import os
import whisper
import librosa
import numpy as np
from typing import Optional, List, Dict
import json
import time

class AudioTranscriber:
    """
    A class to transcribe audio files (including songs) to text.
    Supports multiple transcription methods and audio formats.
    """
    
    def __init__(self, whisper_model_size: str = "base"):
        """
        Initialize the transcriber.
        
        Args:
            whisper_model_size: Size of Whisper model ("tiny", "base", "small", "medium", "large")
        """
        self.recognizer = sr.Recognizer()
        self.whisper_model = None
        self.whisper_model_size = whisper_model_size
        
    def load_whisper_model(self):
        """Load the Whisper model for transcription."""
        if self.whisper_model is None:
            print(f"Loading Whisper model ({self.whisper_model_size})...")
            self.whisper_model = whisper.load_model(self.whisper_model_size)
            print("Whisper model loaded successfully!")
    
    def convert_audio_format(self, input_path: str, output_path: str = None, 
                           target_format: str = "wav") -> str:
        """
        Convert audio file to a compatible format.
        
        Args:
            input_path: Path to input audio file
            output_path: Path for output file (optional)
            target_format: Target audio format (default: wav)
            
        Returns:
            Path to converted audio file
        """
        try:
            audio = AudioSegment.from_file(input_path)
            
            if output_path is None:
                base_name = os.path.splitext(input_path)[0]
                output_path = f"{base_name}_converted.{target_format}"
            
            # Convert to mono and set sample rate for better transcription
            audio = audio.set_channels(1).set_frame_rate(16000)
            audio.export(output_path, format=target_format)
            
            print(f"Audio converted and saved to: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"Error converting audio: {str(e)}")
            return input_path
    
    def transcribe_with_whisper(self, audio_path: str, language: str = None) -> Dict:
        """
        Transcribe audio using OpenAI's Whisper model.
        
        Args:
            audio_path: Path to audio file
            language: Language code (e.g., 'en', 'es', 'fr') - auto-detect if None
            
        Returns:
            Dictionary with transcription results
        """
        self.load_whisper_model()
        
        try:
            print("Transcribing with Whisper...")
            start_time = time.time()
            
            result = self.whisper_model.transcribe(
                audio_path,
                language=language,
                word_timestamps=True,
                verbose=False
            )
            
            end_time = time.time()
            
            return {
                'method': 'whisper',
                'text': result['text'].strip(),
                'language': result.get('language', 'unknown'),
                'segments': result.get('segments', []),
                'processing_time': round(end_time - start_time, 2),
                'confidence': 'high'  # Whisper generally has high confidence
            }
            
        except Exception as e:
            print(f"Error with Whisper transcription: {str(e)}")
            return {'method': 'whisper', 'text': '', 'error': str(e)}
    
    def transcribe_with_speech_recognition(self, audio_path: str, 
                                         engine: str = "google") -> Dict:
        """
        Transcribe audio using speech_recognition library.
        
        Args:
            audio_path: Path to audio file
            engine: Recognition engine ("google", "sphinx", "wit", "bing")
            
        Returns:
            Dictionary with transcription results
        """
        try:
            # Load audio file
            with sr.AudioFile(audio_path) as source:
                # Reduce noise and adjust for ambient noise
                self.recognizer.adjust_for_ambient_noise(source, duration=1)
                audio_data = self.recognizer.record(source)
            
            print(f"Transcribing with {engine}...")
            start_time = time.time()
            
            # Choose recognition method
            if engine == "google":
                text = self.recognizer.recognize_google(audio_data)
            elif engine == "sphinx":
                text = self.recognizer.recognize_sphinx(audio_data)
            elif engine == "wit":
                # You need to provide your wit.ai key
                text = self.recognizer.recognize_wit(audio_data, key="YOUR_WIT_AI_KEY")
            elif engine == "bing":
                # You need to provide your Bing key
                text = self.recognizer.recognize_bing(audio_data, key="YOUR_BING_KEY")
            else:
                raise ValueError(f"Unsupported engine: {engine}")
            
            end_time = time.time()
            
            return {
                'method': f'speech_recognition_{engine}',
                'text': text.strip(),
                'processing_time': round(end_time - start_time, 2),
                'confidence': 'medium'
            }
            
        except sr.UnknownValueError:
            return {
                'method': f'speech_recognition_{engine}',
                'text': '',
                'error': 'Could not understand audio'
            }
        except sr.RequestError as e:
            return {
                'method': f'speech_recognition_{engine}',
                'text': '',
                'error': f'API request failed: {str(e)}'
            }
        except Exception as e:
            return {
                'method': f'speech_recognition_{engine}',
                'text': '',
                'error': str(e)
            }
    
    def chunk_audio(self, audio_path: str, chunk_duration: int = 30) -> List[str]:
        """
        Split audio into smaller chunks for better transcription of long files.
        
        Args:
            audio_path: Path to audio file
            chunk_duration: Duration of each chunk in seconds
            
        Returns:
            List of paths to audio chunks
        """
        try:
            audio = AudioSegment.from_file(audio_path)
            chunk_length_ms = chunk_duration * 1000
            
            chunks = []
            base_name = os.path.splitext(audio_path)[0]
            
            for i, start_time in enumerate(range(0, len(audio), chunk_length_ms)):
                chunk = audio[start_time:start_time + chunk_length_ms]
                chunk_path = f"{base_name}_chunk_{i:03d}.wav"
                chunk.export(chunk_path, format="wav")
                chunks.append(chunk_path)
            
            print(f"Audio split into {len(chunks)} chunks")
            return chunks
            
        except Exception as e:
            print(f"Error chunking audio: {str(e)}")
            return [audio_path]
    
    def transcribe_audio(self, audio_path: str, method: str = "whisper", 
                        language: str = None, chunk_long_audio: bool = True,
                        chunk_duration: int = 30) -> Dict:
        """
        Main transcription method that handles the complete process.
        
        Args:
            audio_path: Path to audio file
            method: Transcription method ("whisper" or "speech_recognition")
            language: Language code for Whisper
            chunk_long_audio: Whether to split long audio files
            chunk_duration: Duration of chunks in seconds
            
        Returns:
            Dictionary with complete transcription results
        """
        if not os.path.exists(audio_path):
            return {'error': f'Audio file not found: {audio_path}'}
        
        print(f"Starting transcription of: {audio_path}")
        
        # Convert audio to compatible format
        converted_path = self.convert_audio_format(audio_path)
        
        # Get audio duration
        audio = AudioSegment.from_file(converted_path)
        duration_seconds = len(audio) / 1000
        
        print(f"Audio duration: {duration_seconds:.2f} seconds")
        
        # Decide whether to chunk the audio
        if chunk_long_audio and duration_seconds > chunk_duration:
            print("Audio is long, splitting into chunks...")
            chunks = self.chunk_audio(converted_path, chunk_duration)
            
            all_results = []
            combined_text = ""
            
            for i, chunk_path in enumerate(chunks):
                print(f"Processing chunk {i+1}/{len(chunks)}")
                
                if method == "whisper":
                    result = self.transcribe_with_whisper(chunk_path, language)
                else:
                    result = self.transcribe_with_speech_recognition(chunk_path)
                
                all_results.append(result)
                if 'text' in result and result['text']:
                    combined_text += result['text'] + " "
                
                # Clean up chunk file
                if chunk_path != converted_path:
                    try:
                        os.remove(chunk_path)
                    except:
                        pass
            
            # Combine results
            final_result = {
                'method': method,
                'text': combined_text.strip(),
                'chunks_processed': len(chunks),
                'individual_results': all_results,
                'total_duration': duration_seconds
            }
            
        else:
            # Process as single file
            if method == "whisper":
                final_result = self.transcribe_with_whisper(converted_path, language)
            else:
                final_result = self.transcribe_with_speech_recognition(converted_path)
            
            final_result['total_duration'] = duration_seconds
        
        # Clean up converted file if it was created
        if converted_path != audio_path:
            try:
                os.remove(converted_path)
            except:
                pass
        
        return final_result
    
    def save_transcription(self, result: Dict, output_path: str, 
                          include_metadata: bool = True):
        """
        Save transcription results to a file.
        
        Args:
            result: Transcription result dictionary
            output_path: Path to save the transcription
            include_metadata: Whether to include metadata in output
        """
        try:
            if output_path.endswith('.json'):
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
            else:
                with open(output_path, 'w', encoding='utf-8') as f:
                    if include_metadata:
                        f.write(f"# Transcription Results\n")
                        f.write(f"Method: {result.get('method', 'unknown')}\n")
                        f.write(f"Duration: {result.get('total_duration', 'unknown')} seconds\n")
                        if 'language' in result:
                            f.write(f"Language: {result['language']}\n")
                        f.write(f"\n## Transcribed Text:\n\n")
                    
                    f.write(result.get('text', 'No text transcribed'))
            
            print(f"Transcription saved to: {output_path}")
            
        except Exception as e:
            print(f"Error saving transcription: {str(e)}")

def main():
    """Example usage of the AudioTranscriber class."""
    
    # Initialize transcriber
    transcriber = AudioTranscriber(whisper_model_size="base")
    
    # Example file path (replace with your audio file)
    audio_file = "your_audio_file.mp3"  # Can be mp3, wav, m4a, etc.
    
    if not os.path.exists(audio_file):
        print("Please provide a valid audio file path")
        return
    
    # Transcribe using Whisper (recommended for songs/music)
    print("=== Transcribing with Whisper ===")
    result = transcriber.transcribe_audio(
        audio_file, 
        method="whisper",
        language=None,  # Auto-detect language
        chunk_long_audio=True
    )
    
    if 'text' in result and result['text']:
        print(f"\nTranscribed text:\n{result['text']}")
        
        # Save results
        base_name = os.path.splitext(audio_file)[0]
        transcriber.save_transcription(result, f"{base_name}_transcription.txt")
        transcriber.save_transcription(result, f"{base_name}_transcription.json")
    else:
        print(f"Transcription failed: {result.get('error', 'Unknown error')}")

if __name__ == "__main__":
    # Installation instructions
    print("Required packages:")
    print("pip install SpeechRecognition pydub openai-whisper librosa numpy")
    print("You may also need: pip install pyaudio")
    print("\nFor different audio formats, you might need ffmpeg:")
    print("- Windows: Download from https://ffmpeg.org/")
    print("- macOS: brew install ffmpeg")
    print("- Linux: sudo apt install ffmpeg")
    print("\n" + "="*50 + "\n")
    
    main()
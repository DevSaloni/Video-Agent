import os
import shutil

import yt_dlp
from pydub import AudioSegment


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOWNLOAD_DIR = os.path.join(PROJECT_DIR, "downloads")
os.makedirs(DOWNLOAD_DIR, exist_ok=True)


def download_youtube_audio(url: str) -> str:
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")
    ydl_opts = {
        "format": "worstaudio/worst",           # smaller file = faster & more reliable download
        "outtmpl": output_path,
        "socket_timeout": 30,
        "retries": 15,
        "fragment_retries": 15,
        "extractor_retries": 5,
        "remote_components": ["ejs:github"],
        "http_headers": {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
        },
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "quiet": False,                          # show progress so we can see what's happening
        "no_warnings": False,
    }
    node_path = shutil.which("node")
    if node_path:
        ydl_opts["js_runtimes"] = {"node": {"path": node_path}}
    proxy = os.getenv("YOUTUBE_PROXY")
    if proxy:
        ydl_opts["proxy"] = proxy

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = os.path.splitext(ydl.prepare_filename(info))[0] + ".wav"
    return filename



def convert_to_wav(input_path: str) -> str:
    """Convert an audio/video file to 16 kHz mono WAV."""
    base_path = os.path.splitext(input_path)[0]
    output_path = base_path + "_16k_mono.wav"
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(output_path, format="wav")
    return output_path



def chunk_audio(wav_path:str, chunk_minutes:int=10)-> list:
    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = chunk_minutes * 60 * 1000

    chunks = []

    for i , start in enumerate(range(0,len(audio), chunk_ms)):
        chunk = audio[start:start +chunk_ms]
        chunk_path = f"{wav_path}_chunk{i}.wav"
        chunk.export(chunk_path, format="wav")

        chunks.append(chunk_path)
    
    return chunks


def process_input(source:str) -> list:
    if source.startswith("http://") or source.startswith("https://"):
        print("Detected Youtube URL. Downloading audio...")
        wav_path = download_youtube_audio(source)
    else:
        print("Detected local file. converting to wav...")
        wav_path = convert_to_wav(source)
    
    print("chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready - {len(chunks)} chunks(s) created")
    return chunks

    










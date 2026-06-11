import os
import subprocess
import sys
import time
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    print("Please install playwright first: pip install playwright && playwright install")
    exit(1)

def extract_audio(video_url, output_audio_path="output_audio.wav"):
    m3u8_url = None

    def handle_request(request):
        nonlocal m3u8_url
        # Look for the m3u8 playlist URL in the network requests
        # Xiaoeknow (小鹅通) typically uses URLs containing .m3u8
        if ".m3u8" in request.url and not m3u8_url:
            m3u8_url = request.url
            print(f"\n[+] Found HLS stream URL: {m3u8_url}")

    with sync_playwright() as p:
        # Launch browser in headed mode so you can log in manually if required
        print("[*] Launching browser...")
        browser = p.chromium.launch(headless=False)
        context = browser.new_context()
        page = context.new_page()
        
        # Listen to all network requests to catch the video stream
        page.on("request", handle_request)
        
        print(f"[*] Navigating to {video_url}...")
        page.goto(video_url)
        
        print("[*] Please log in if prompted and click PLAY on the video.")
        print("[*] Waiting for the video stream URL to be captured...")
        
        # Wait until we capture the m3u8 URL (timeout after 5 minutes)
        timeout = 300 
        elapsed = 0
        while not m3u8_url and elapsed < timeout:
            page.wait_for_timeout(1000)
            elapsed += 1
            
        browser.close()

    if m3u8_url:
        print("\n[*] Starting audio extraction using ffmpeg...")
        # Use ffmpeg to download the HLS stream and convert to WAV audio
        # -y: overwrite output file
        # -headers: pass Referer to bypass basic hotlink protection
        # -i: input url
        # -vn: disable video
        # -acodec pcm_s16le -ar 16000 -ac 1: convert to 16kHz mono WAV (ideal for speech-to-text)
        
        # Extract the base domain for the Referer header
        from urllib.parse import urlparse
        parsed_url = urlparse(video_url)
        referer = f"{parsed_url.scheme}://{parsed_url.netloc}/"
        
        command = [
            "ffmpeg", "-y",
            "-headers", f"Referer: {referer}",
            "-i", m3u8_url,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            output_audio_path
        ]
        
        try:
            subprocess.run(command, check=True)
            print(f"\n[+] Success! Audio saved to {output_audio_path}")
        except subprocess.CalledProcessError as e:
            print(f"\n[-] ffmpeg extraction failed: {e}")
        except FileNotFoundError:
            print("\n[-] ffmpeg is not installed. Please install ffmpeg first (e.g., sudo apt install ffmpeg or brew install ffmpeg).")
    else:
        print("\n[-] Could not find the video stream URL. Make sure you played the video.")

if __name__ == "__main__":
    # Get video URL from environment variable or command line argument
    if len(sys.argv) > 1:
        TARGET_VIDEO_URL = sys.argv[1]
        output_filename = sys.argv[2] if len(sys.argv) > 2 else "lecture_audio.wav"
    else:
        TARGET_VIDEO_URL = os.getenv("XIAOEKNOW_VIDEO_URL")
        output_filename = "lecture_audio.wav"

    if not TARGET_VIDEO_URL:
        print("Error: No video URL provided.")
        print("Usage: python extract_xiaoeknow_audio.py <VIDEO_URL> [OUTPUT_FILE]")
        print("   Or: Set XIAOEKNOW_VIDEO_URL in .env file")
        sys.exit(1)

    print(f"Extracting audio from: {TARGET_VIDEO_URL}")
    print(f"Output file: {output_filename}")
    extract_audio(TARGET_VIDEO_URL, output_filename)


import os
import time
import asyncio
import json
import requests
import whisper
import urllib.parse
import shutil
from googleapiclient.discovery import build
from google import genai

class APICore:
    def __init__(self, system_persona="You are a helpful AI assistant."):
        self.system_persona = system_persona
        
        # Load keys from env
        self.youtube_api_key = os.environ.get("YOUTUBE_API_KEY")
        self.youtube_channel_id = os.environ.get("YOUTUBE_CHANNEL_ID")
        self.suno_api_key = os.environ.get("SUNO_API_KEY")
        self.suno_api_url = os.environ.get("SUNO_API_URL", "https://suno-api-virid-eta.vercel.app")
        self.deepseek_api_key = os.environ.get("DEEPSEEK_API_KEY")
        self.ollama_host = os.environ.get("OLLAMA_HOST", "http://localhost")
        self.ollama_port = os.environ.get("OLLAMA_PORT", "11434")
        self.ollama_model = os.environ.get("OLLAMA_MODEL", "llama3")
        self.gemini_api_key = os.environ.get("GEMINI_API_KEY")
        
        # Initialize Gemini
        if self.gemini_api_key:
            self.gemini_client = genai.Client(api_key=self.gemini_api_key)
        else:
            self.gemini_client = None
            
        # Whisper is lazy-loaded to save memory if not used
        self._whisper_model = None

    def get_whisper_model(self):
        if not self._whisper_model:
            print("Loading Whisper model...")
            self._whisper_model = whisper.load_model("base")
            print("Whisper model loaded.")
        return self._whisper_model

    # --- YouTube API Methods ---
    def get_channel_stats(self):
        """Fetch basic channel stats."""
        if not self.youtube_api_key or not self.youtube_channel_id:
            raise ValueError("YouTube API Key or Channel ID missing")
            
        youtube = build('youtube', 'v3', developerKey=self.youtube_api_key)
        request = youtube.channels().list(
            part="statistics,snippet",
            id=self.youtube_channel_id
        )
        response = request.execute()
        
        if response.get('items'):
            return response['items'][0]
        return None

    def fetch_videos(self, order='date', max_results=10):
        """Fetch videos from the channel."""
        if not self.youtube_api_key or not self.youtube_channel_id:
            raise ValueError("YouTube API Key or Channel ID missing")
            
        youtube = build('youtube', 'v3', developerKey=self.youtube_api_key)
        search_response = youtube.search().list(
            channelId=self.youtube_channel_id,
            type="video",
            order=order,
            part="id,snippet",
            maxResults=max_results
        ).execute()
        
        videos = []
        video_ids = [item['id']['videoId'] for item in search_response.get('items', [])]
        
        if not video_ids:
            return videos
            
        videos_response = youtube.videos().list(
            id=",".join(video_ids),
            part="statistics,snippet"
        ).execute()
        
        for item in videos_response.get('items', []):
            videos.append({
                'title': item['snippet']['title'],
                'views': int(item['statistics'].get('viewCount', 0)),
                'date': item['snippet']['publishedAt'][:10]
            })
            
        if order == 'date':
            videos.sort(key=lambda x: x['date'], reverse=True)
        elif order == 'viewCount':
            videos.sort(key=lambda x: x['views'], reverse=True)
            
        return videos

    # --- Suno Audio API Methods ---
    async def generate_suno_song(self, title, style, lyrics, instrumental, user_id, progress_callback=None):
        """Generate and download a song from Suno AI."""
        if not self.suno_api_key:
            raise ValueError("Suno API key not configured")
            
        headers = {
            "Authorization": f"Bearer {self.suno_api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "prompt": lyrics if not instrumental else "",
            "style": style,
            "title": title[:80] if title else "My Song",
            "customMode": True,
            "instrumental": instrumental,
            "model": "V4_5ALL",
            "callBackUrl": "https://webhook.site/dummy" # Required by API but unused
        }
        
        loop = asyncio.get_running_loop()
        endpoint = f"{self.suno_api_url.rstrip('/')}/api/v1/generate"
        
        response = await loop.run_in_executor(None, lambda: requests.post(endpoint, json=payload, headers=headers, timeout=30))
        response.raise_for_status()
        result = response.json()
        
        if result.get("code") != 200:
            raise Exception(f"Suno Creation Error: {result.get('msg')}")
            
        task_id = result.get("data", {}).get("taskId")
        if not task_id:
            raise Exception("No taskId returned.")
            
        if progress_callback:
            await progress_callback(f"Song requested! Task ID: {task_id}. Waiting ~2-5 minutes...")
            
        # Polling
        poll_endpoint = f"{self.suno_api_url.rstrip('/')}/api/v1/generate/record-info?taskId={task_id}"
        audio_url = None
        
        for _ in range(30):
            await asyncio.sleep(15)
            poll_resp = await loop.run_in_executor(None, lambda: requests.get(poll_endpoint, headers=headers, timeout=30))
            poll_resp.raise_for_status()
            p_res = poll_resp.json()
            
            status = p_res.get("data", {}).get("status")
            if status == "SUCCESS":
                suno_data = p_res.get("data", {}).get("response", {}).get("sunoData", [])
                if suno_data:
                    audio_url = suno_data[0].get("audioUrl")
                break
            elif status in ["CREATE_TASK_FAILED", "GENERATE_AUDIO_FAILED", "SENSITIVE_WORD_ERROR"]:
                raise Exception(f"Suno task failed: {status}")
                
        if not audio_url:
            raise Exception("Generation timed out.")
            
        if progress_callback:
            await progress_callback("Downloading finished song...")
            
        os.makedirs("downloaded_music", exist_ok=True)
        audio_resp = await loop.run_in_executor(None, lambda: requests.get(audio_url, timeout=60))
        audio_resp.raise_for_status()
        
        filepath = f"downloaded_music/generated_song_{user_id}_{int(time.time())}.mp3"
        with open(filepath, "wb") as f:
            f.write(audio_resp.content)
            
        return filepath

    async def get_all_suno_songs(self):
        """Fetch all previously generated suno songs via the background server."""
        loop = asyncio.get_running_loop()
        endpoint = "http://127.0.0.1:5004/api/v1/songs"
        
        resp = await loop.run_in_executor(None, lambda: requests.get(endpoint, timeout=30))
        resp.raise_for_status()
        result = resp.json()
        return result.get("data", [])

    # --- Video & FFmpeg Methods ---
    def _get_ffmpeg_path(self):
        import shutil, glob, os
        if shutil.which("ffmpeg"):
            return "ffmpeg"
            
        # Fallback to the winget installation you just ran
        localappdata = os.environ.get("LOCALAPPDATA", "")
        if localappdata:
            pattern = os.path.join(localappdata, "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg_*", "ffmpeg-*", "bin", "ffmpeg.exe")
            matches = glob.glob(pattern)
            if matches:
                return matches[-1]
                
        return "ffmpeg"

    async def create_cinematic_image(self, prompt, output_path):
        """Generate an image via Pollinations AI."""
        encoded = urllib.parse.quote(prompt)
        url = f"https://image.pollinations.ai/prompt/{encoded}?width=1920&height=1080&nologo=true"
        loop = asyncio.get_running_loop()
        resp = await loop.run_in_executor(None, lambda: requests.get(url, timeout=30))
        resp.raise_for_status()
        with open(output_path, "wb") as f:
            f.write(resp.content)
            
    async def create_raw_video(self, base_title, safe_title, source_audio_path, progress_callback=None):
        """Pipeline to generate an image and merge it with audio into an MP4."""
        output_dir = os.path.join("ready_to_upload", safe_title)
        os.makedirs(output_dir, exist_ok=True)
        
        if progress_callback:
            await progress_callback("Step 1/3: Generating cinematic cover image...")
            
        # Try to use Gemini to enhance the prompt
        try:
            enhancement_prompt = f"Write a scenic, highly detailed, visually stunning image prompt for an AI image generator. The image should perfectly represent a song titled '{base_title}'. Do NOT include any text, letters, or words in the image itself. Make it cinematic and 16:9 ratio compatible."
            enhanced = self.gemini_client.models.generate_content(
                model='gemini-2.5-flash',
                contents=enhancement_prompt,
            ).text.replace('\n', ' ').strip()
        except:
            enhanced = f"A beautiful, scenic, highly detailed, cinematic background representing the song {base_title}. No text, no words, 8k resolution, masterpiece."
            
        if len(enhanced) > 800: enhanced = enhanced[:800]
        
        target_image_path = os.path.join(output_dir, f"{safe_title}.jpg")
        target_audio_path = os.path.join(output_dir, f"{safe_title}.mp3")
        
        try:
            await self.create_cinematic_image(enhanced, target_image_path)
        except Exception as e:
            print(f"Failed enhanced image fetch, using basic fallback: {e}")
            await self.create_cinematic_image(f"beautiful abstract background of song {base_title}", target_image_path)
            
        shutil.copy2(source_audio_path, target_audio_path)
        
        if progress_callback:
            await progress_callback("Step 2/3: Merging audio and image into MP4...")
            
        output_mp4_path = os.path.join(output_dir, f"{safe_title}.mp4")
        ffmpeg_cmd = [
            self._get_ffmpeg_path(), "-y", "-loop", "1",
            "-i", target_image_path,
            "-i", target_audio_path,
            "-c:v", "libx264", "-tune", "stillimage",
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:a", "aac", "-b:a", "192k",
            "-pix_fmt", "yuv420p", "-shortest", 
            output_mp4_path
        ]
        
        process = await asyncio.create_subprocess_exec(*ffmpeg_cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        _, stderr = await process.communicate()
        
        if process.returncode != 0:
            raise Exception(f"FFmpeg Error: {stderr.decode('utf-8')}")
            
        if progress_callback:
            await progress_callback("Step 3/3: Video ready for upload.")
            
        return output_mp4_path

    async def merge_and_upload_youtube(self, title, description, tags, image_path, audio_path, output_mp4_path, progress_callback=None, publish_at=None):
        if progress_callback:
            await progress_callback("Step 1/2: Merging audio and image into MP4 locally...")
            
        ffmpeg_cmd = [
            self._get_ffmpeg_path(), "-y", "-loop", "1",
            "-i", image_path,
            "-i", audio_path,
            "-c:v", "libx264", "-tune", "stillimage",
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:a", "aac", "-b:a", "192k",
            "-pix_fmt", "yuv420p", "-shortest", 
            output_mp4_path
        ]
        
        process = await asyncio.create_subprocess_exec(*ffmpeg_cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        _, stderr = await process.communicate()
        
        if process.returncode != 0:
            raise Exception(f"FFmpeg Error: {stderr.decode('utf-8')}")
            
        if progress_callback:
            await progress_callback("Step 2/2: Uploading video to YouTube. If this stalls, check the bot server terminal for a Google authentication prompt...")

        from google_auth_oauthlib.flow import InstalledAppFlow
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload

        SCOPES = ['https://www.googleapis.com/auth/youtube.upload']
        loop = asyncio.get_running_loop()

        def _upload():
            creds = None
            if os.path.exists('token.json'):
                creds = Credentials.from_authorized_user_file('token.json', SCOPES)
            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    creds.refresh(Request())
                else:
                    if not os.path.exists('client_secrets.json'):
                        raise Exception("Missing 'client_secrets.json'. Please download your OAuth 2.0 Client credentials from Google Cloud Console and save it as client_secrets.json in the bot directory.")
                    flow = InstalledAppFlow.from_client_secrets_file('client_secrets.json', SCOPES)
                    creds = flow.run_local_server(port=0)
                with open('token.json', 'w') as token:
                    token.write(creds.to_json())

            youtube = build('youtube', 'v3', credentials=creds)

            body = {
                'snippet': {
                    'title': title,
                    'description': description,
                    'tags': [t.strip() for t in tags.split(',') if t.strip()][:15], # Youtube limits tag count
                    'categoryId': '10' # Music
                },
                'status': {
                    'privacyStatus': 'private' if publish_at else 'public',
                    'selfDeclaredMadeForKids': False
                }
            }
            if publish_at:
                body['status']['publishAt'] = publish_at

            media = MediaFileUpload(output_mp4_path, chunksize=-1, resumable=True)
            request = youtube.videos().insert(part=','.join(body.keys()), body=body, media_body=media)
            response = request.execute()
            return response

        response = await loop.run_in_executor(None, _upload)
        return response.get('id')

    # --- LLM Text Methods ---
    async def chat_gemini(self, prompt):
        if not self.gemini_client:
            raise ValueError("Gemini API key not configured")
        loop = asyncio.get_running_loop()
        response = await loop.run_in_executor(
            None,
            lambda: self.gemini_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[prompt],
                config={"system_instruction": self.system_persona}
            )
        )
        return response.text

    async def chat_deepseek(self, prompt):
        if not self.deepseek_api_key:
            raise ValueError("DeepSeek API key not configured")
        headers = {"Authorization": f"Bearer {self.deepseek_api_key}", "Content-Type": "application/json"}
        payload = {"model": "deepseek-chat", "messages": [{"role": "system", "content": self.system_persona}, {"role": "user", "content": prompt}]}
        loop = asyncio.get_running_loop()
        resp = await loop.run_in_executor(None, lambda: requests.post("https://api.deepseek.com/chat/completions", json=payload, headers=headers, timeout=60))
        resp.raise_for_status()
        return resp.json()['choices'][0]['message']['content']

    async def chat_ollama(self, prompt):
        payload = {"model": self.ollama_model, "prompt": f"System: {self.system_persona}\nUser: {prompt}", "stream": False}
        endpoint = f"{self.ollama_host.rstrip('/')}:{self.ollama_port}/api/generate"
        loop = asyncio.get_running_loop()
        resp = await loop.run_in_executor(None, lambda: requests.post(endpoint, json=payload, timeout=120))
        resp.raise_for_status()
        return resp.json()['response']

    # --- Audio Transcription ---
    def transcribe_audio(self, filepath):
        """Transcribe audio fully synchronously using Whisper."""
        model = self.get_whisper_model()
        return model.transcribe(filepath)["text"].strip()

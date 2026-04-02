import os
import sys
import asyncio
import json
import io
import base64
import shutil
import requests as http_requests
from dotenv import load_dotenv
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CommandHandler, MessageHandler, CallbackQueryHandler, filters, ContextTypes, ConversationHandler

# Configure Logging
import logging
import datetime

os.makedirs("logs", exist_ok=True)
current_date = datetime.date.today().strftime("%Y-%m-%d")
log_file = os.path.join("logs", f"log{current_date}.log")

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Import the new decoupled API Core
from api_core import APICore

# Load environment variables
load_dotenv()

# Read all .env variables directly
TELEGRAM_BOT_TOKEN   = os.environ.get("TELEGRAM_BOT_TOKEN")
GEMINI_API_KEY       = os.environ.get("GEMINI_API_KEY")
DEEPSEEK_API_KEY     = os.environ.get("DEEPSEEK_API_KEY")
SYSTEM_PERSONA       = os.environ.get("SYSTEM_PERSONA", "You are a helpful AI assistant.")
YOUTUBE_API_KEY      = os.environ.get("YOUTUBE_API_KEY")
YOUTUBE_CHANNEL_ID   = os.environ.get("YOUTUBE_CHANNEL_ID")
SUNO_API_KEY         = os.environ.get("SUNO_API_KEY")
SUNO_API_URL         = os.environ.get("SUNO_API_URL", "https://api.sunoapi.org")
SUNO_PROMPT          = os.environ.get("SUNO_PROMPT", "Create a fun song.")
OLLAMA_HOST          = os.environ.get("OLLAMA_HOST", "http://localhost")
OLLAMA_PORT          = os.environ.get("OLLAMA_PORT", "11434")
OLLAMA_MODEL         = os.environ.get("OLLAMA_MODEL", "llama3")
GOOGLE_EMAIL         = os.environ.get("GOOGLE_EMAIL")
GOOGLE_PASSWORD      = os.environ.get("GOOGLE_PASSWORD")
SCRAPER_API_URL      = os.environ.get("SCRAPER_API_URL", "http://localhost:5003")

if not TELEGRAM_BOT_TOKEN:
    print("Error: TELEGRAM_BOT_TOKEN environment variable is not set.", file=sys.stderr)
    print("Please set it in your .env file.", file=sys.stderr)
    sys.exit(1)

# Initialize the shared API core
api = APICore(system_persona=SYSTEM_PERSONA)


# ─── Scraper API HTTP Client ─────────────────────────────────────────────────
class ScraperAPIClient:
    """HTTP client for communicating with scraping API servers.
    Works with any server that exposes /v1/chat/completions."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def is_healthy(self) -> bool:
        """Check if the scraping server is up and ready."""
        try:
            r = http_requests.get(f"{self.base_url}/health", timeout=5)
            return r.status_code == 200 and r.json().get("status") == "ready"
        except Exception:
            return False

    def generate_content_sync(self, prompt: str, timeout: int = 120) -> dict:
        """Send a prompt to the scraping server and return {text, images}.
        Images are returned as raw bytes (decoded from base64 transport)."""
        try:
            payload = {
                "messages": [{"role": "user", "content": prompt}],
                "timeout": timeout,
            }
            r = http_requests.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                timeout=timeout + 30,  # HTTP timeout > scraper timeout
            )
            r.raise_for_status()
            data = r.json()

            # Parse OpenAI-compatible response
            choice = data.get("choices", [{}])[0]
            msg = choice.get("message", {})
            text = msg.get("content", "")
            images_b64 = msg.get("images", [])

            # Decode base64 images back to bytes
            images = []
            for b64 in images_b64:
                try:
                    images.append(base64.b64decode(b64))
                except Exception:
                    pass

            return {"text": text, "images": images}

        except http_requests.exceptions.ConnectionError:
            return {"text": "❌ Cannot connect to scraping server. Is it running?", "images": []}
        except http_requests.exceptions.Timeout:
            return {"text": "❌ Scraping server timed out.", "images": []}
        except Exception as e:
            return {"text": f"❌ Scraper API error: {e}", "images": []}

    async def generate_content_async(self, prompt: str, timeout: int = 120) -> dict:
        """Async wrapper — runs HTTP call in executor."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, lambda: self.generate_content_sync(prompt, timeout)
        )


# Global scraper client
scraper = ScraperAPIClient(SCRAPER_API_URL)

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Send a message when the command /start is issued."""
    user = update.effective_user
    await update.message.reply_html(
        rf"Hi {user.mention_html()}! I'm your Gemini AI assistant. Send me a message and I'll reply using Gemini."
    )

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Send a message when the command /help is issued."""
    help_text = (
        "Here are the available actions you can take:\n\n"
        "🗣️ *Send Text/Audio*\n"
        "Just send a text or voice message, and I will reply using Google's Gemini AI.\n\n"
        "📜 */star [topic]*\n"
        "Generate a creative YouTube video script. You can provide an optional topic.\n\n"
        "📊 */get_channel_data*\n"
        "Fetch your lifetime YouTube channel statistics (views, subscribers, video count).\n\n"
        "🆕 */recent_videos*\n"
        "Fetch your 10 most recently uploaded videos.\n\n"
        "🔥 */top_videos*\n"
        "Fetch your 10 highest performing videos by view count.\n\n"
        "🎥 */all_videos*\n"
        "Fetch a list of up to 50 of your videos.\n\n"
        "🎵 */create_video*\n"
        "Automatically generate a song/video about your top 10 YouTube videos using AI.\n\n"
        "🎤 */create_custom_music*\n"
        "Create a custom song by providing your own title, style, and lyrics!\n\n"
        "🎼 */all_song_in_suno*\n"
        "List all generated songs available in your Suno workspace.\n\n"
        "🎬 */create_raw_video*\n"
        "Generate a raw video given an already generated custom song.\n\n"
        "🎧 */downloaded_songs*\n"
        "List and preview all currently downloaded AI songs.\n\n"
        "📺 */ready_videos*\n"
        "List and preview all fully generated raw videos ready for upload.\n\n"
        "✍️ */createlyrics*\n"
        "Generate original song lyrics using AI, preview them, then choose to make music immediately or save for later.\n\n"
        "📂 */givealllyrics*\n"
        "Browse all saved lyrics. Preview, generate a song, or delete any entry.\n\n"
        "🖼 */imagine <description>*\n"
        "Generate an image using the AI scraping server.\n\n"
        "❓ */help*\n"
        "Show this help message."
    )
    await update.message.reply_markdown(help_text)

async def star_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Generate a YouTube video script."""
    print(f"Received /star command from {update.effective_user.first_name}")
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action='typing')

    try:
        prompt = "Please write a creative and engaging YouTube video script."
        if context.args:
            topic = " ".join(context.args)
            prompt = f"Please write a creative and engaging YouTube video script about: {topic}"

        # Call the Gemini API
        response = api.gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[prompt],
            config={"system_instruction": "You are an expert YouTube scriptwriter."}
        )
        
        await update.message.reply_text(response.text)
        print("YouTube script sent successfully.\n")
        
    except Exception as e:
        print(f"Error calling Gemini API for /star: {e}", file=sys.stderr)
        await update.message.reply_text("Sorry, I encountered an error generating the script.")

async def get_channel_data_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Fetch and display YouTube channel statistics."""
    print(f"Received /get_channel_data command from {update.effective_user.first_name}")
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action='typing')

    if not YOUTUBE_API_KEY or not YOUTUBE_CHANNEL_ID:
        await update.message.reply_text("Error: YouTube API Key or Channel ID is missing from the environment variables.")
        return

    try:
        channel = api.get_channel_stats()

        if channel:
            stats = channel['statistics']
            snippet = channel['snippet']
            
            # Format the output
            message =  f"📊 **Channel Data for {snippet.get('title', 'Unknown')}** 📊\n\n"
            message += f"👁️ Total Lifetime Views: {int(stats.get('viewCount', 0)):,}\n"
            message += f"👥 Total Subscribers: {int(stats.get('subscriberCount', 0)):,}\n"
            message += f"🎬 Total Videos: {int(stats.get('videoCount', 0)):,}\n"
            
            await update.message.reply_markdown(message)
            print("Channel data sent successfully.\n")
        else:
            await update.message.reply_text("No channel found with that ID.")

    except Exception as e:
        print(f"Error fetching YouTube data: {e}", file=sys.stderr)
        await update.message.reply_text("Sorry, I encountered an error while fetching your channel data.")

async def get_recent_videos_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Fetch 10 recent videos."""
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action='typing')
    try:
        videos = api.fetch_videos(order='date', max_results=10)
        if not videos:
            await update.message.reply_text("No videos found.")
            return
            
        message = "🆕 **Top 10 Recent Videos** 🆕\n\n"
        for i, v in enumerate(videos, 1):
            message += f"{i}. 🎬 {v['title']}\n   👀 {v['views']:,} views | 📅 {v['date']}\n\n"
            
        await update.message.reply_markdown(message)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        await update.message.reply_text("Failed to fetch videos.")

async def get_top_videos_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Fetch 10 top performing videos by views."""
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action='typing')
    try:
        videos = api.fetch_videos(order='viewCount', max_results=10)
        if not videos:
            await update.message.reply_text("No videos found.")
            return
            
        message = "🔥 **Top 10 Performing Videos** 🔥\n\n"
        for i, v in enumerate(videos, 1):
            message += f"{i}. 🎬 {v['title']}\n   👀 {v['views']:,} views | 📅 {v['date']}\n\n"
            
        await update.message.reply_markdown(message)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        await update.message.reply_text("Failed to fetch videos.")

async def get_all_videos_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Fetch up to 50 videos."""
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action='typing')
    try:
        videos = api.fetch_videos(order='date', max_results=50)
        if not videos:
            await update.message.reply_text("No videos found.")
            return
            
        message = f"🎥 **All Videos (Top {len(videos)})** 🎥\n\n"
        for i, v in enumerate(videos, 1):
            # Keep it slightly more compact for the long list
            message += f"`{v['date']}` | 👀 {v['views']:,} | {v['title']}\n"
            
        await update.message.reply_markdown(message)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        await update.message.reply_text("Failed to fetch videos.")

async def all_song_in_suno_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Fetch all generated songs from Suno."""
    print(f"Received /all_song_in_suno command from {update.effective_user.first_name}")
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action='typing')
    
    try:
        songs = await api.get_all_suno_songs()
        if not songs:
            await update.message.reply_text("No generated songs found on Suno.")
            return
            
        message = "🎵 **All Generated Suno Songs** 🎵\n\n"
        for i, title in enumerate(songs, 1):
            message += f"{i}. {title}\n"
            
        if len(message) > 4000:
            message = message[:4000] + "\n...and more."
            
        await update.message.reply_markdown(message)
    except Exception as e:
        print(f"Error fetching all songs: {e}", file=sys.stderr)
        await update.message.reply_text("Sorry, I encountered an error fetching the generated songs.")

# --- Interactive Preview Commands ---

async def list_downloaded_songs_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """List all downloaded songs with inline buttons to preview them."""
    if not os.path.exists("downloaded_music"):
        await update.message.reply_text("No downloaded music folder found.")
        return
        
    files = [f for f in sorted(os.listdir("downloaded_music")) if f.endswith(".mp3")]
    if not files:
        await update.message.reply_text("No downloaded songs found.")
        return
        
    keyboard = []
    for f in files:
        clean_name = f.replace("generated_song_", "").replace(".mp3", "")
        # The callback data contains the filename so we know what to send
        # Be careful of length limits (64 bytes)
        callback_data = f"preview_song_{f}"
        # If the filename is super long, we might need a mapping, but for now we try direct:
        if len(callback_data) > 64:
             callback_data = callback_data[:64]
             
        keyboard.append([InlineKeyboardButton(clean_name, callback_data=callback_data)])
        
    reply_markup = InlineKeyboardMarkup(keyboard)
    await update.message.reply_text("🎧 **Downloaded Songs:**\nClick a song to preview it.", reply_markup=reply_markup, parse_mode='Markdown')

async def list_ready_videos_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """List all ready videos with inline buttons to preview them."""
    if not os.path.exists("ready_to_upload"):
        await update.message.reply_text("No ready videos folder found.")
        return
        
    # the folder structure is ready_to_upload/Title/Title.mp4
    video_paths = []
    for root, dirs, files in os.walk("ready_to_upload"):
        for f in files:
            if f.endswith(".mp4"):
                # store relative path like Title/Title.mp4
                rel_path = os.path.relpath(os.path.join(root, f), "ready_to_upload")
                video_paths.append(rel_path)
                
    if not video_paths:
        await update.message.reply_text("No ready videos found.")
        return
        
    keyboard = []
    for p in sorted(video_paths):
        # We use the folder name / file name
        clean_name = os.path.basename(p).replace(".mp4", "")
        
        callback_data = f"preview_video_{p}"
        if len(callback_data) > 64:
             # Just use the basename if too long
             callback_data = f"preview_video_{os.path.basename(p)}"[:64]
             
        keyboard.append([InlineKeyboardButton(clean_name, callback_data=callback_data)])
        
    reply_markup = InlineKeyboardMarkup(keyboard)
    await update.message.reply_text("📺 **Ready Videos:**\nClick a video to preview it.", reply_markup=reply_markup, parse_mode='Markdown')

async def handle_preview_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle callback button clicks for previewing media outside of workflows."""
    query = update.callback_query
    await query.answer()
    
    data = query.data
    
    if data.startswith("preview_song_"):
        filename = data.replace("preview_song_", "")
        filepath = os.path.join("downloaded_music", filename)
        
        if os.path.exists(filepath):
            await context.bot.send_chat_action(chat_id=update.effective_chat.id, action='upload_audio')
            with open(filepath, "rb") as audio:
                await context.bot.send_audio(
                    chat_id=update.effective_chat.id, 
                    audio=audio, 
                    caption=f"🎧 Preview: {filename.replace('generated_song_', '').replace('.mp3', '')}"
                )
        else:
            await query.message.reply_text(f"Sorry, could not find {filename}.")
            
    elif data.startswith("preview_video_"):
        rel_path = data.replace("preview_video_", "")
        filepath = os.path.join("ready_to_upload", rel_path)
        
        # fallback trying to guess the path if it was truncated
        if not os.path.exists(filepath):
            filepath = os.path.join("ready_to_upload", rel_path.replace(".mp4", ""), rel_path)
            
        if os.path.exists(filepath):
            await context.bot.send_chat_action(chat_id=update.effective_chat.id, action='upload_video')
            with open(filepath, "rb") as video:
                await context.bot.send_video(
                    chat_id=update.effective_chat.id, 
                    video=video, 
                    caption=f"📺 Preview: {os.path.basename(filepath)}"
                )
        else:
            await query.message.reply_text(f"Sorry, could not find the video {rel_path}.")
            


async def execute_suno_generation(title: str, style: str, lyrics: str, instrumental: bool, update: Update, context: ContextTypes.DEFAULT_TYPE, status_message):
    """Helper function to execute the Suno API generation, polling, and downloading process."""
    try:
        async def update_status(msg):
            try:
                await status_message.edit_text(msg, parse_mode='Markdown')
            except:
                pass
                
        audio_filename = await api.generate_suno_song(
            title=title, 
            style=style, 
            lyrics=lyrics, 
            instrumental=instrumental, 
            user_id=update.effective_user.id,
            progress_callback=update_status
        )
        
        # Send back to user
        try:
            await status_message.delete()
        except:
            pass
            
        caption = f"🎵 **{title}**\n🎸 _Style:_ {style}\n\nHere is your custom song!"
        with open(audio_filename, "rb") as audio:
            await context.bot.send_audio(chat_id=update.effective_chat.id, audio=audio, caption=caption, parse_mode='Markdown')
            
        print(f"Successfully generated and sent audio: {audio_filename}")
        
    except Exception as e:
        print(f"Error in Suno execution: {e}", file=sys.stderr)
        try:
            await status_message.edit_text(f"❌ Custom song generation failed: {e}")
        except:
            pass

async def create_video_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Automated workflow to generate a song based on top youtube videos."""
    print(f"Received /create_video command from {update.effective_user.first_name}")
    
    if not SUNO_API_KEY:
        await update.message.reply_text("Error: SUNO_API_KEY is not configured in .env")
        return

    # Keep user informed since this is a multi-step slow process
    status_message = await update.message.reply_text("⏳ Step 1/3: Reading channel facts from fact.txt...")
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action='typing')

    try:
        # Step 1: Read existing fact.txt
        try:
            with open("fact.txt", "r") as f:
                fact_content = f.read()
        except FileNotFoundError:
            await status_message.edit_text("❌ `fact.txt` not found. Please create one with facts about the channel before running this command.", parse_mode='Markdown')
            return
            
        await status_message.edit_text("⏳ Step 2/3: Generating AI song prompt and lyrics from your facts...")

        # Step 2: Generate JSON prompt using Gemini
        json_schema_prompt = f"""
{SUNO_PROMPT}

Channel Facts:
{fact_content}

You must return ONLY a valid JSON object with the following exact keys:
"title": (A short, catchy title for the song)
"style": (The musical genre or acoustic style, e.g. "Funk Music", "Upbeat Pop", "Synthwave")
"lyrics": (The actual lyrics of the song with verse/chorus markers like [Verse 1], [Chorus])
"""
        response = api.gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[json_schema_prompt],
            config={"response_mime_type": "application/json"}
        )
        
        try:
            song_data = json.loads(response.text)
        except json.JSONDecodeError:
            print(f"Failed to parse Gemini JSON: {response.text}")
            await status_message.edit_text("Error: AI failed to generate valid song metadata.")
            return

        title = song_data.get("title", "My YouTube Journey")
        style = song_data.get("style", "Pop")
        lyrics = song_data.get("lyrics", "")

        await status_message.edit_text(f"⏳ Step 3/3: Requesting song generation from Suno...\n\n_Title:_ {title}\n_Style:_ {style}")
        print(f"Suno parameters generated:\nTitle: {title}\nStyle: {style}\nLyrics:\n{lyrics}")

        # Step 3: Call external Suno API using the new helper
        await execute_suno_generation(title=title, style=style, lyrics=lyrics, instrumental=False, update=update, context=context, status_message=status_message)

    except Exception as e:
        print(f"Error in create_video automation workflow: {e}", file=sys.stderr)
        await update.message.reply_text("Sorry, I encountered an unexpected error during the auto-generation process.")

# --- Raw Video Generation Conversation Handler States ---
SELECT_AUDIO_RAW = range(1)

async def process_raw_video_bg_task(chat_id: int, bot, base_title: str, safe_title: str, source_audio_path: str):
    """Background task to generate image, copy files, merge with ffmpeg, and send video."""
    try:
        status_message = await bot.send_message(chat_id=chat_id, text=f"✨ Creating raw video for `{base_title}`...\n\n_Initializing..._", parse_mode='Markdown')
        
        async def update_status(msg):
            try:
                await status_message.edit_text(f"✨ Creating raw video for `{base_title}`...\n\n_{msg}_", parse_mode='Markdown')
            except:
                pass
                
        output_mp4_path = await api.create_raw_video(
            base_title=base_title,
            safe_title=safe_title,
            source_audio_path=source_audio_path,
            progress_callback=update_status
        )
        
        # Step 4: Send the video back
        with open(output_mp4_path, "rb") as video:
            await bot.send_video(
                chat_id=chat_id, 
                video=video, 
                caption=f"🎥 **{base_title}**\n\nYour raw video is ready and saved to `ready_to_upload/{safe_title}/`!",
                parse_mode='Markdown'
            )
            
        try:
            await status_message.delete()
        except:
            pass
        
    except Exception as e:
        print(f"Error in background video generation workflow: {e}", file=sys.stderr)
        try:
            await bot.send_message(chat_id=chat_id, text=f"Sorry, an error occurred while generating the video: {e}")
        except:
            pass

async def create_raw_video_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Start the raw video generation workflow by listing available audio files."""
    os.makedirs("downloaded_music", exist_ok=True)
    files = [f for f in sorted(os.listdir("downloaded_music")) if f.endswith(".mp3")]
    
    if not files:
        await update.message.reply_text("No downloaded music found. Please use /create_custom_music first to generate some songs!")
        return ConversationHandler.END
        
    # We no longer strictly need to store the files list in user_data since the callback can hold the filename,
    # but storing it can help validate. Let's just use the callback data.
    
    keyboard = []
    for f in files:
        clean_name = f.replace("generated_song_", "").replace(".mp3", "")
        # Prefix for this specific conversation handler
        callback_data = f"select_raw_{f}"
        if len(callback_data) > 64:
            callback_data = callback_data[:64]
        keyboard.append([InlineKeyboardButton(clean_name, callback_data=callback_data)])
        
    keyboard.append([InlineKeyboardButton("❌ Cancel", callback_data="cancel_raw")])
    reply_markup = InlineKeyboardMarkup(keyboard)
    
    await update.message.reply_text(
        "🎵 **Select a song to convert into a Raw Music Video:**\n"
        "_Click the song you want to use._",
        reply_markup=reply_markup,
        parse_mode='Markdown'
    )
    return SELECT_AUDIO_RAW

async def process_raw_video_selection(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Process the user's callback selection, and spawn a background task."""
    query = update.callback_query
    await query.answer()
    
    data = query.data
    
    if data == "cancel_raw":
        await query.edit_message_text("Raw video creation canceled.")
        return ConversationHandler.END
        
    if not data.startswith("select_raw_"):
        return SELECT_AUDIO_RAW
        
    filename = data.replace("select_raw_", "")
    
    # We edit the message to just show the text to avoid pressing again
    await query.edit_message_text(f"Selected: `{filename.replace('.mp3', '')}`")
    
    try:
        source_audio_path = os.path.join("downloaded_music", filename)
        
        if not os.path.exists(source_audio_path):
            await query.message.reply_text(f"File {filename} no longer exists.")
            return ConversationHandler.END
            
        # Clean up the title for the folder name and prompt
        import re as standard_re
        base_title = standard_re.sub(r'generated_song_\d+_', '', filename).replace('.mp3', '')
        if not base_title or base_title.isdigit():
            base_title = "Custom_Music_Track"
            
        safe_title = "".join([c if c.isalnum() else "_" for c in base_title])
        
        chat_id = update.effective_chat.id
        await query.message.reply_text(f"Starting video generation for `{base_title}` in the background. You can continue using the bot!", parse_mode='Markdown')
        
        # Spawn background task
        asyncio.create_task(process_raw_video_bg_task(
            chat_id=chat_id,
            bot=context.bot,
            base_title=base_title,
            safe_title=safe_title,
            source_audio_path=source_audio_path
        ))
        
        return ConversationHandler.END
        
    except Exception as e:
        print(f"Error starting video generation workflow: {e}", file=sys.stderr)
        await query.message.reply_text(f"Sorry, an error occurred: {e}")
        return ConversationHandler.END

async def cancel_raw_video(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Cancel the video generation process."""
    await update.message.reply_text("Raw video creation canceled.")
    return ConversationHandler.END

# --- Custom Music Conversation Handler States ---
TITLE, STYLE, LYRICS = range(3)

async def create_custom_music_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Start the custom music creation form."""
    await update.message.reply_text("🎵 Let's create some custom music! \n\nFirst, what should the **Title** be?\n\n_(Type /cancel to abort at any time)_", parse_mode='Markdown')
    return TITLE

async def custom_music_title(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Store the title and ask for the style."""
    context.user_data['custom_title'] = update.message.text
    await update.message.reply_text(f"Got it! Title: **{update.message.text}**\n\nNow, what **Style** or genre should the music be? (e.g., 'Upbeat Pop', 'Heavy Metal')", parse_mode='Markdown')
    return STYLE

async def custom_music_style(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Store the style and ask for lyrics."""
    context.user_data['custom_style'] = update.message.text
    await update.message.reply_text(f"Awesome! Style: **{update.message.text}**\n\nFinally, send me the **Lyrics** for the song.\n\n_If you want an instrumental track with auto-generated or no lyrics, type `none` or `skip`._", parse_mode='Markdown')
    return LYRICS

async def custom_music_lyrics(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Store lyrics, determine instrumental flag, and start generation."""
    user_lyrics = update.message.text.strip()
    
    if user_lyrics.lower() in ['none', 'skip', 'instrumental', 'no']:
        context.user_data['custom_lyrics'] = ""
        context.user_data['custom_instrumental'] = True
    else:
        context.user_data['custom_lyrics'] = user_lyrics
        context.user_data['custom_instrumental'] = False
        
    status_message = await update.message.reply_text("✨ Processing your request...")
    
    # Trigger the generation logic here
    await execute_suno_generation(
        title=context.user_data.get('custom_title', ''),
        style=context.user_data.get('custom_style', ''),
        lyrics=context.user_data.get('custom_lyrics', ''),
        instrumental=context.user_data.get('custom_instrumental', False),
        update=update,
        context=context,
        status_message=status_message
    )
    
    return ConversationHandler.END

async def cancel_custom_music(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Cancel the custom music creation form."""
    await update.message.reply_text("Custom music creation canceled.")
    return ConversationHandler.END

async def run_with_thinking_animation(update, async_func):
    """Shows an animated loading bar while awaiting the provided async function."""
    status_msg = await update.message.reply_text("🤔 Thinking...\n[▒▒▒▒▒▒▒▒▒▒]")
    
    async def animate_thinking():
        bars = ["▒▒▒▒▒▒▒▒▒▒", "█▒▒▒▒▒▒▒▒▒", "██▒▒▒▒▒▒▒▒", "███▒▒▒▒▒▒▒", "████▒▒▒▒▒▒", "█████▒▒▒▒▒", "██████▒▒▒▒", "███████▒▒▒", "████████▒▒", "█████████▒", "██████████"]
        i = 0
        direction = 1
        try:
            while True:
                await asyncio.sleep(1.5)
                i += direction
                if i >= len(bars) - 1 or i <= 0:
                    direction *= -1
                try:
                    await status_msg.edit_text(f"🤔 Thinking...\n[{bars[i]}]")
                except Exception:
                    pass
        except asyncio.CancelledError:
            pass

    anim_task = asyncio.create_task(animate_thinking())
    
    try:
        return await async_func()
    finally:
        anim_task.cancel()
        try:
            await status_msg.delete()
        except Exception:
            pass

async def run_with_image_animation(update, async_func):
    """Shows an animated image-creation progress while awaiting the provided async function."""
    status_msg = await update.message.reply_text("🎨 Creating image...\n[▒▒▒▒▒▒▒▒▒▒]")
    
    async def animate_image():
        bars = ["▒▒▒▒▒▒▒▒▒▒", "█▒▒▒▒▒▒▒▒▒", "██▒▒▒▒▒▒▒▒", "███▒▒▒▒▒▒▒", "████▒▒▒▒▒▒", "█████▒▒▒▒▒", "██████▒▒▒▒", "███████▒▒▒", "████████▒▒", "█████████▒", "██████████"]
        phases = ["🖌️ Sketching...", "🎨 Painting...", "✨ Adding details...", "🖼️ Rendering...", "🔍 Refining...", "💫 Almost done..."]
        i = 0
        direction = 1
        phase_idx = 0
        cycle = 0
        try:
            while True:
                await asyncio.sleep(2)
                i += direction
                if i >= len(bars) - 1 or i <= 0:
                    direction *= -1
                    cycle += 1
                    if cycle % 2 == 0:
                        phase_idx = min(phase_idx + 1, len(phases) - 1)
                try:
                    await status_msg.edit_text(f"{phases[phase_idx]}\n[{bars[i]}]")
                except Exception:
                    pass
        except asyncio.CancelledError:
            pass

    anim_task = asyncio.create_task(animate_image())
    
    try:
        return await async_func()
    finally:
        anim_task.cancel()
        try:
            await status_msg.delete()
        except Exception:
            pass

async def send_browser_response(update: Update, result):
    """Send a scraper API result dict (text + images) back to the user."""
    text = result.get("text", "") if isinstance(result, dict) else str(result)
    images = result.get("images", []) if isinstance(result, dict) else []

    # Send each image first
    for img_bytes in images:
        try:
            bio = io.BytesIO(img_bytes)
            bio.name = "generated_image.png"
            await update.message.reply_photo(
                photo=bio,
                read_timeout=60,
                write_timeout=60,
                connect_timeout=60
            )
        except Exception as e:
            print(f"Failed to send image: {e}", file=sys.stderr)

    # Send text if there is any (or if there were no images at all)
    if text:
        await update.message.reply_text(text)
    elif not images:
        await update.message.reply_text("The response came back empty.")

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle incoming text messages via the scraper API server."""
    user_message = update.message.text or update.message.caption or ""
    if not user_message and not update.message.photo and not update.message.document:
        return

    print(f"Received message from {update.effective_user.first_name}: {user_message}")
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action='typing')

    try:
        result = await run_with_thinking_animation(update, lambda: scraper.generate_content_async(user_message, timeout=300))
        await send_browser_response(update, result)
        print("Reply sent successfully.\n")

    except Exception as e:
        print(f"Error in handle_message: {e}", file=sys.stderr)
        await update.message.reply_text("Sorry, I encountered an error processing your request.")

async def imagine_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Generate an image using the scraper API server. Usage: /imagine <description>"""
    prompt_text = " ".join(context.args) if context.args else ""
    if not prompt_text:
        await update.message.reply_text("Please provide a description after /imagine.\nExample: `/imagine a sunset over a mountain lake`", parse_mode='Markdown')
        return

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action='upload_photo')
    full_prompt = f"Generate an image of: {prompt_text}"
    result = await run_with_image_animation(update, lambda: scraper.generate_content_async(full_prompt, timeout=300))
    await send_browser_response(update, result)

async def handle_media(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle incoming photos and documents — currently not supported via API servers."""
    await update.message.reply_text("⚠️ Image/file uploads are not supported via the scraper API server. Please send text messages instead.")

async def handle_audio(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle incoming audio/voice messages."""
    print(f"Received audio from {update.effective_user.first_name}")
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action='record_voice')

    audio_file_id = None
    if update.message.voice:
        audio_file_id = update.message.voice.file_id
    elif update.message.audio:
        audio_file_id = update.message.audio.file_id
        
    if not audio_file_id:
        return

    try:
        # Download the file from Telegram
        file = await context.bot.get_file(audio_file_id)
        local_filename = f"temp_tg_audio_{update.effective_user.id}.ogg"
        await file.download_to_drive(local_filename)
        
        print(f"Downloaded audio to {local_filename}, transcribing with Whisper...")
        
        # Transcribe the audio using the API core
        transcribed_text = api.transcribe_audio(local_filename)
        
        print(f"Transcription complete: '{transcribed_text}'")
        
        # Determine the prompt
        base_prompt = "The user sent an audio message. Here is the transcript:"
        caption_text = f" They also included this caption: '{update.message.caption}'" if update.message.caption else ""
        
        final_prompt = f"{base_prompt} \"{transcribed_text}\"\n{caption_text}\n\nPlease respond to the user based on their voice message."
        
        result = await run_with_thinking_animation(update, lambda: scraper.generate_content_async(final_prompt, timeout=300))
        await send_browser_response(update, result)
        print("Audio reply sent successfully.\n")
        
        # Cleanup
        try:
            os.remove(local_filename)
            print("Cleaned up temporary audio files.")
        except Exception as cleanup_error:
            print(f"Error cleaning up files: {cleanup_error}", file=sys.stderr)
        
    except Exception as e:
        print(f"Error processing audio message: {e}", file=sys.stderr)
        await update.message.reply_text("Sorry, I encountered an error while processing your audio.")

async def post_init(application: Application):
    """Check scraper API health and migrate old lyrics."""
    old_dir = "alllyrics"
    new_dir = "allmusic"
    if os.path.exists(old_dir):
        os.makedirs(new_dir, exist_ok=True)
        for f in os.listdir(old_dir):
            if f.endswith(".json"):
                base = f[:-5]
                target_dir = os.path.join(new_dir, base)
                os.makedirs(target_dir, exist_ok=True)
                import shutil
                try:
                    shutil.move(os.path.join(old_dir, f), os.path.join(target_dir, "lyrics.txt"))
                except: pass
        try: os.rmdir(old_dir)
        except: pass

    print(f"Scraper API URL: {SCRAPER_API_URL}")
    if scraper.is_healthy():
        print("✅ Scraper API server is ready!")
    else:
        print("⚠️ Scraper API server is not reachable. Make sure it is running.")

async def post_shutdown(application: Application):
    """Nothing to clean up — scraper servers run independently."""
    print("Telegram bot shutting down.")


# ─── Music Management ────────────────────────────────────────────────────────
MUSIC_DIR = "allmusic"

def _ensure_music_dir():
    os.makedirs(MUSIC_DIR, exist_ok=True)

def _safe_filename(title: str) -> str:
    """Convert a song title to a safe folder name."""
    safe = "".join(c if c.isalnum() or c in " _-" else "_" for c in title).strip()
    return safe[:40] or "untitled"

async def createlyrics_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Generate song lyrics as JSON using Gemini, then show a preview with actions."""
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action='typing')
    

    lyric_prompt = f"""You are a professional music lyricist.
Based on this musical style inspiration:

{SUNO_PROMPT}
Generate ORIGINAL song lyrics in JSON format with EXACTLY these three fields:
{{
  "title": "A creative, catchy song title (max 60 chars)",
  "style": "A concise music style description for Suno AI (e.g. 'upbeat funk pop, heavy bass, energetic')",
  "lyrics": "Complete song lyrics here with labeled sections like [Verse 1], [Chorus], etc."
}}
Output ONLY the raw JSON. No markdown, no explanation, no code blocks."""

    try:
        result = await scraper.generate_content_async(lyric_prompt, timeout=120)
        raw = result.get("text", "") if isinstance(result, dict) else str(result)
        
        print("\n=== DEBUG: /createlyrics RAW RESPONSE ===")
        print(repr(raw))
        print("=========================================\n")
        
        # Extract the JSON block by finding the first '{' and the last '}'
        start_idx = raw.find('{')
        end_idx = raw.rfind('}')
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            json_str = raw[start_idx:end_idx+1]
            print(f"DEBUG: Extracted JSON block (len={len(json_str)})")
        else:
            json_str = raw
            print("DEBUG: No {} boundaries found, trying to parse full raw string.")

        data = json.loads(json_str)
        title   = str(data.get("title", "Untitled")).strip()
        style   = str(data.get("style", "")).strip()
        lyrics  = str(data.get("lyrics", "")).strip()
    except json.JSONDecodeError as decode_err:
        print(f"JSONDecodeError: {decode_err}", file=sys.stderr)
        await update.message.reply_text(f"❌ Failed to parse lyrics from AI. The AI didn't output proper JSON.\n\nError: {decode_err}")
        return
    except Exception as e:
        print(f"Exception in createlyrics: {e}", file=sys.stderr)
        await update.message.reply_text(f"❌ Error generating lyrics: {e}")
        return

    # Store temporarily in context so the callback can access it
    context.user_data["pending_lyrics"] = {"title": title, "style": style, "lyrics": lyrics}

    preview = (
        f"🎵 *{title}*\n\n"
        f"🎸 *Style:* `{style}`\n\n"
        f"📝 *Lyrics:*\n```\n{lyrics[:1200]}{'...' if len(lyrics) > 1200 else ''}\n```"
    )

    keyboard = InlineKeyboardMarkup([
        [
            InlineKeyboardButton("🎵 Make Music Now",  callback_data="lyrics_action_live"),
            InlineKeyboardButton("💾 Save for Later",  callback_data="lyrics_action_save"),
        ],
        [InlineKeyboardButton("🗑 Discard",            callback_data="lyrics_action_discard")],
    ])

    await update.message.reply_markdown(preview, reply_markup=keyboard)


async def givealllyrics_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """List all saved music folders, each with action buttons."""
    _ensure_music_dir()
    folders = sorted([f for f in os.listdir(MUSIC_DIR) if os.path.isdir(os.path.join(MUSIC_DIR, f))])

    if not folders:
        await update.message.reply_text("📂 No saved music yet. Use /createlyrics to generate some!")
        return

    lines = [f"📂 *Saved Music — {len(folders)} song(s)*\n"]
    keyboard_rows = []
    
    for i, fname in enumerate(folders[:50], 1):
        title_display = fname
        lines.append(f"{i}. {title_display}")
        
        song_dir = os.path.join(MUSIC_DIR, fname)
        has_lyrics = os.path.exists(os.path.join(song_dir, "lyrics.txt"))
        has_thumb = os.path.exists(os.path.join(song_dir, "thumbnail.jpg"))
        has_song = os.path.exists(os.path.join(song_dir, "song.mp3"))
        
        row = [InlineKeyboardButton("👁 Preview", callback_data=f"lyr_prev_{fname}")]
        
        if has_lyrics and not has_song:
            row.append(InlineKeyboardButton("🎵 Gen Song", callback_data=f"lyr_gen_song_{fname}"))
        if has_lyrics and not has_thumb:
            row.append(InlineKeyboardButton("🖼️ Gen Thumb", callback_data=f"lyr_gen_thumb_{fname}"))
            
        if has_song and has_thumb:
            row.insert(0, InlineKeyboardButton("📤 Upload YT", callback_data=f"lyr_yt_{fname}"))
            
        row.append(InlineKeyboardButton("🗑", callback_data=f"lyr_del_{fname}"))
        keyboard_rows.append(row)

    await update.message.reply_markdown(
        "\n".join(lines),
        reply_markup=InlineKeyboardMarkup(keyboard_rows)
    )

async def handle_lyrics_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle all lyrics-related inline button presses."""
    query = update.callback_query
    await query.answer()
    data = query.data

    # ── Pending lyrics actions (from /createlyrics preview) ──────────────────
    if data.startswith("lyrics_action_"):
        action = data[len("lyrics_action_"):]
        pending = context.user_data.get("pending_lyrics")

        if not pending:
            await query.edit_message_text("⚠️ Lyrics session expired. Run /createlyrics again.")
            return

        title, style, lyrics = pending["title"], pending["style"], pending["lyrics"]

        if action == "discard":
            context.user_data.pop("pending_lyrics", None)
            await query.edit_message_text("🗑 Lyrics discarded.")
            return

        if action == "save":
            _ensure_music_dir()
            safe = _safe_filename(title)
            song_dir = os.path.join(MUSIC_DIR, safe)
            os.makedirs(song_dir, exist_ok=True)
            
            fpath = os.path.join(song_dir, "lyrics.txt")
            with open(fpath, "w", encoding="utf-8") as f:
                json.dump(pending, f, ensure_ascii=False, indent=2)
            context.user_data.pop("pending_lyrics", None)
            await query.edit_message_text(
                f"💾 Saved to `allmusic/{safe}/`!\nUse /givealllyrics to view it.",
                parse_mode="Markdown"
            )
            return

        if action == "live":
            context.user_data.pop("pending_lyrics", None)
            await query.edit_message_text(f"🎶 Launching music generation for *{title}*...", parse_mode="Markdown")
            
            _ensure_music_dir()
            safe = _safe_filename(title)
            song_dir = os.path.join(MUSIC_DIR, safe)
            os.makedirs(song_dir, exist_ok=True)
            fpath = os.path.join(song_dir, "lyrics.txt")
            with open(fpath, "w", encoding="utf-8") as f:
                json.dump({"title": title, "style": style, "lyrics": lyrics}, f, ensure_ascii=False, indent=2)
                
            await _generate_from_lyrics(query.message, context, title, style, lyrics, instrumental=False, target_dir=song_dir)
            return

    # ── Saved Music actions (from /givealllyrics) ──────────────────────
    if data.startswith("lyr_prev_"):
        fname = data[len("lyr_prev_"):]
        song_dir = os.path.join(MUSIC_DIR, fname)
        fpath = os.path.join(song_dir, "lyrics.txt")
        if not os.path.exists(fpath):
            await query.edit_message_text("⚠️ Lyrics file not found.")
            return
        with open(fpath, encoding="utf-8") as f:
            ldata = json.load(f)
        title  = ldata.get('title', fname)
        style  = ldata.get('style', '')
        lyrics = ldata.get('lyrics', '')

        # Store in pending so the action buttons work
        context.user_data["pending_lyrics"] = {"title": title, "style": style, "lyrics": lyrics}

        preview = (
            f"🎵 *{title}*\n\n"
            f"🎸 *Style:* `{style}`\n\n"
            f"📝 *Lyrics:*\n```\n{lyrics[:1200]}{'...' if len(lyrics) > 1200 else ''}\n```"
        )
        keyboard = InlineKeyboardMarkup([
            [
                InlineKeyboardButton("🎵 Make Music Now", callback_data="lyrics_action_live"),
            ],
            [InlineKeyboardButton("⬅️ Back", callback_data="lyrics_action_discard")],
        ])
        await query.message.reply_markdown(preview, reply_markup=keyboard)
        return

    if data.startswith("lyr_del_"):
        fname = data[len("lyr_del_"):]
        song_dir = os.path.join(MUSIC_DIR, fname)
        if os.path.exists(song_dir):
            import shutil
            shutil.rmtree(song_dir)
            await query.edit_message_text(f"🗑 Deleted `{fname}` folder.", parse_mode="Markdown")
        else:
            await query.edit_message_text("⚠️ Folder already gone.")
        return

    if data.startswith("lyr_gen_song_"):
        fname = data[len("lyr_gen_song_"):]
        song_dir = os.path.join(MUSIC_DIR, fname)
        fpath = os.path.join(song_dir, "lyrics.txt")
        if not os.path.exists(fpath):
            await query.edit_message_text("⚠️ Lyrics file not found.")
            return
        with open(fpath, encoding="utf-8") as f:
            ldata = json.load(f)
        title  = ldata.get("title", fname)
        style  = ldata.get("style", "")
        lyrics = ldata.get("lyrics", "")
        await query.edit_message_text(f"🎶 Launching music generation for *{title}*...", parse_mode="Markdown")
        await _generate_from_lyrics(query.message, context, title, style, lyrics, instrumental=False, target_dir=song_dir)
        return

    if data.startswith("lyr_gen_thumb_"):
        fname = data[len("lyr_gen_thumb_"):]
        await query.edit_message_text(f"🖼️ Generating thumbnail for *{fname}*...", parse_mode="Markdown")
        # Start thumbnail gen as background task
        import asyncio
        asyncio.create_task(_generate_thumbnail_task(query.message, context, fname))
        return

    # Image thumbnail save/discard callbacks
    if data.startswith("thumb_save_"):
        fname = data[len("thumb_save_"):]
        pending_image = context.user_data.get(f"pending_thumb_{fname}")
        if not pending_image:
            await query.edit_message_caption(caption="⚠️ Thumbnail session expired.")
            return
        
        song_dir = os.path.join(MUSIC_DIR, fname)
        os.makedirs(song_dir, exist_ok=True)
        with open(os.path.join(song_dir, "thumbnail.jpg"), "wb") as f:
            f.write(pending_image)
        
        context.user_data.pop(f"pending_thumb_{fname}", None)
        await query.edit_message_caption(caption="💾 Thumbnail saved successfully!")
        return

    if data.startswith("thumb_discard_"):
        fname = data[len("thumb_discard_"):]
        context.user_data.pop(f"pending_thumb_{fname}", None)
        await query.edit_message_caption(caption="🗑 Thumbnail discarded.")
        return

    # Add Youtube trigger
    if data.startswith("lyr_yt_"):
        fname = data[len("lyr_yt_"):]
        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("🚀 Upload Now", callback_data=f"yt_now_{fname}")],
            [InlineKeyboardButton("🕒 Schedule", callback_data=f"yt_sched_{fname}")]
        ])
        await query.edit_message_text(f"📤 How do you want to upload *{fname}*?", reply_markup=keyboard, parse_mode="Markdown")
        return
        
    if data.startswith("yt_now_"):
        fname = data[len("yt_now_"):]
        await query.edit_message_text(f"📤 Preparing upload for *{fname}*...", parse_mode="Markdown")
        import asyncio
        asyncio.create_task(_upload_youtube_task(query.message, context, fname))
        return

async def _upload_youtube_task(message, context, fname, publish_at=None):
    song_dir = os.path.join(MUSIC_DIR, fname)
    fpath = os.path.join(song_dir, "lyrics.txt")
    with open(fpath, encoding="utf-8") as f:
        ldata = json.load(f)
        
    title = ldata.get("title", fname)
    style = ldata.get("style", "")
    description = f"Style: {style}\n\nLyrics:\n{ldata.get('lyrics', '')}"[:4900]
    
    tags = os.environ.get("YOUTUBE_TAGS", "music")
    image_path = os.path.join(song_dir, "thumbnail.jpg")
    audio_path = os.path.join(song_dir, "song.mp3")
    output_mp4_path = os.path.join(song_dir, f"{_safe_filename(fname)}.mp4")

    try:
        async def update_status(msg):
            try:
                await message.edit_text(f"📤 *{title}*\n\n_{msg}_", parse_mode='Markdown', read_timeout=30, write_timeout=30)
            except: pass

        video_id = await api.merge_and_upload_youtube(
            title=title[:100],
            description=description,
            tags=tags,
            image_path=image_path,
            audio_path=audio_path,
            output_mp4_path=output_mp4_path,
            progress_callback=update_status,
            publish_at=publish_at
        )
        
        try:
            await message.edit_text(f"✅ Successfully uploaded *{title}* to YouTube!\nWatch here: https://youtu.be/{video_id}", parse_mode='Markdown', disable_web_page_preview=True, read_timeout=60, write_timeout=60)
        except Exception as e:
            print(f"Failed to edit success message (network saturated?): {e}", file=sys.stderr)
            await message.reply_text(f"✅ Successfully uploaded *{title}* to YouTube!\nWatch here: https://youtu.be/{video_id}", parse_mode='Markdown', disable_web_page_preview=True, read_timeout=60, write_timeout=60)
            
       
        try:
            shutil.rmtree(song_dir, ignore_errors=True)
            await message.reply_text(f"🧹 Cleaned up local files for *{title}*.", disable_notification=True)
        except Exception as clean_err:
            print(f"Failed to clean up directory {song_dir}: {clean_err}")
    except Exception as e:
        
        print(f"YouTube upload error: {e}", file=sys.stderr)
        try:
            await message.edit_text(f"❌ Upload failed for *{title}*:\n{e}", parse_mode='Markdown', read_timeout=60, write_timeout=60)
        except Exception as msg_e:
            print(f"Failed to edit error message: {msg_e}", file=sys.stderr)
            try:
                await message.reply_text(f"❌ Upload failed for *{title}*:\n{e}", parse_mode='Markdown', read_timeout=60, write_timeout=60)
            except: pass

async def _generate_thumbnail_task(message, context, fname):
    song_dir = os.path.join(MUSIC_DIR, fname)
    fpath = os.path.join(song_dir, "lyrics.txt")
    with open(fpath, encoding="utf-8") as f:
        ldata = json.load(f)
        
    title = ldata.get("title", fname)
    style = ldata.get("style", "")
    lyrics = ldata.get("lyrics", "")

    prompt = f"You are an expert prompt engineer. Write a 1-sentence image generation prompt for an album cover thumbnail for the song '{title}' with musical style '{style}'. Output ONLY the prompt text, no intro, no tags."
    
    try:
        # Ask AI for prompt
        text_result = await scraper.generate_content_async(prompt, timeout=60)
        img_prompt = text_result.get("text", "").strip()
        
        await message.reply_text(f"🖼️ Generated prompt: `{img_prompt}`\nNow rendering image...", parse_mode="Markdown")
        
        # Ask AI to generate image
        img_result = await scraper.generate_content_async(f"Create image  {img_prompt}", timeout=120)
        
        images = img_result.get("images", [])
        if not images:
            raise Exception("No image was returned by the scraper.")
            
        import base64
        image_bytes = base64.b64decode(images[0]) if isinstance(images[0], str) else images[0]
        
        context.user_data[f"pending_thumb_{fname}"] = image_bytes
        
        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("💾 Save Thumbnail", callback_data=f"thumb_save_{fname}")],
            [InlineKeyboardButton("🗑 Discard", callback_data=f"thumb_discard_{fname}")]
        ])
        
        await message.reply_photo(
            photo=image_bytes,
            caption=f"Thumbnail preview for *{title}*\nPrompt used: {img_prompt[:100]}...",
            reply_markup=keyboard,
            parse_mode="Markdown"
        )
        
    except Exception as e:
        
        print(f"Failed to gen thumbnail: {e}", file=sys.stderr)
        await message.reply_text(f"❌ Failed to generate thumbnail: {e}")


async def _generate_from_lyrics(message, context, title: str, style: str, lyrics: str, instrumental: bool, target_dir: str = None):
    """Shared helper: run Suno generation from title/style/lyrics."""
    user_id = message.chat_id

    async def progress(msg: str):
        await message.reply_text(msg)

    try:
        filepath = await api.generate_suno_song(
            title=title,
            style=style,
            lyrics=lyrics,
            instrumental=instrumental,
            user_id=user_id,
            progress_callback=progress
        )
        
        if target_dir and os.path.exists(target_dir):
            import shutil
            new_filepath = os.path.join(target_dir, "song.mp3")
            shutil.copy(filepath, new_filepath)
        
        await message.reply_audio(
            audio=open(filepath, "rb"),
            title=title,
            caption=f"🎵 *{title}*\n🎸 Style: {style}",
            parse_mode="Markdown"
        )
    except Exception as e:
        await message.reply_text(f"❌ Music generation failed: {e}")


async def gensong_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/gensong — three modes:
    1. After a lyrics preview (pending_lyrics exists) → generate song immediately.
    2. /gensong <title>               → load alllyrics/<title>.json and generate.
    3. /gensong (no args, no pending) → generate fresh lyrics, show preview with auto-gen button.
    """
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action='typing')

    # ─── Mode 1: pending_lyrics from a previous preview ───────────────────────
    pending = context.user_data.get("pending_lyrics")
    if pending and not context.args:
        title  = pending["title"]
        style  = pending["style"]
        lyrics = pending["lyrics"]
        context.user_data.pop("pending_lyrics", None)
        await update.message.reply_text(f"🎶 Generating song for *{title}*...", parse_mode="Markdown")
        await _generate_from_lyrics(update.message, context, title, style, lyrics, instrumental=False)
        return

    # ─── Mode 2: /gensong <title> — look for saved file ──────────────────────
    if context.args:
        query_title = " ".join(context.args)
        safe = _safe_filename(query_title)
        song_dir = os.path.join(MUSIC_DIR, safe)
        fpath = os.path.join(song_dir, "lyrics.txt")
        
        if not os.path.exists(fpath):
            _ensure_music_dir()
            matches = [f for f in os.listdir(MUSIC_DIR)
                       if f.lower().startswith(safe.lower()) and os.path.isdir(os.path.join(MUSIC_DIR, f))]
            if matches:
                 song_dir = os.path.join(MUSIC_DIR, matches[0])
                 fpath = os.path.join(song_dir, "lyrics.txt")

        if os.path.exists(fpath):
            with open(fpath, encoding="utf-8") as f:
                ldata = json.load(f)
            title  = ldata.get("title", query_title)
            style  = ldata.get("style", "")
            lyrics = ldata.get("lyrics", "")
            await update.message.reply_text(f"🎶 Generating song for *{title}*...", parse_mode="Markdown")
            await _generate_from_lyrics(update.message, context, title, style, lyrics, instrumental=False, target_dir=song_dir)
            return
        else:
            await update.message.reply_text(
                f"⚠️ No saved music found for *{query_title}*.\n"
                "Generating fresh lyrics and then making the song...",
                parse_mode="Markdown"
            )
            topic = query_title  # fall through to Mode 3 with this topic
    else:
        topic = None

    # ─── Mode 3: generate fresh lyrics, preview, then auto-generate ──────────
    # Always use the current scraper for lyrics generation
    if not scraper.is_healthy():
        await update.message.reply_text("❌ Scraper API server is not ready. Please check if it's running.")
        return

    topic_line = f"The song should be about: {topic}" if topic else ""
    lyric_prompt = f"""You are a professional music lyricist.
Based on this musical style inspiration:
---
{SUNO_PROMPT}
---
{topic_line}
Generate ORIGINAL song lyrics in JSON format with EXACTLY these three fields:
{{
  "title": "A creative, catchy song title (max 60 chars)",
  "style": "A concise music style description for Suno AI (e.g. 'upbeat funk pop, heavy bass, energetic')",
  "lyrics": "Complete song lyrics here with labeled sections like [Verse 1], [Chorus], etc."
}}
Output ONLY the raw JSON. No markdown, no explanation, no code blocks."""

    await update.message.reply_text("🎵 Generating lyrics... please wait.")
    try:
        result = await scraper.generate_content_async(lyric_prompt, timeout=120)
        raw = result.get("text", "") if isinstance(result, dict) else str(result)
        
        # Extract the JSON block by finding the first '{' and the last '}'
        start_idx = raw.find('{')
        end_idx = raw.rfind('}')
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            json_str = raw[start_idx:end_idx+1]
        else:
            json_str = raw

        data = json.loads(json_str)
        title  = str(data.get("title", "Untitled")).strip()
        style  = str(data.get("style", "")).strip()
        lyrics = str(data.get("lyrics", "")).strip()
    except Exception as e:
        print(f"Failed to parse lyrics JSON: {raw}", file=sys.stderr)
        await update.message.reply_text(f"❌ Failed to parse lyrics from AI: {e}")
        return

    # Store in pending so the callback can use it
    context.user_data["pending_lyrics"] = {"title": title, "style": style, "lyrics": lyrics}

    preview = (
        f"🎵 *{title}*\n\n"
        f"🎸 *Style:* `{style}`\n\n"
        f"📝 *Lyrics:*\n```\n{lyrics[:1200]}{'...' if len(lyrics) > 1200 else ''}\n```"
    )
    keyboard = InlineKeyboardMarkup([
        [InlineKeyboardButton("🚀 Generate Song Now", callback_data="lyrics_action_live")],
        [
            InlineKeyboardButton("💾 Save for Later", callback_data="lyrics_action_save"),
            InlineKeyboardButton("🗑 Discard",        callback_data="lyrics_action_discard"),
        ],
    ])
    await update.message.reply_markdown(preview, reply_markup=keyboard)


AWAITING_YT_DATE = 99

async def yt_schedule_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    data = query.data
    fname = data[len("yt_sched_"):]
    context.user_data['yt_sched_fname'] = fname
    
    await query.edit_message_text(
        f"📅 Please type the date and time to publish *{fname}*.\n"
        f"Format: `YYYY-MM-DD HH:MM` (e.g., `2026-05-15 14:00`)\n"
        f"Or type /cancel to go back.",
        parse_mode="Markdown"
    )
    return AWAITING_YT_DATE

async def yt_schedule_receive_date(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_text = update.message.text.strip()
    fname = context.user_data.get('yt_sched_fname')
    
    if not fname:
        await update.message.reply_text("⚠️ Session expired. Please start over.")
        return ConversationHandler.END
        
    try:
        from datetime import datetime, timezone
        import dateutil.parser
        
        parsed_date = dateutil.parser.parse(user_text)
        if not parsed_date.tzinfo:
            parsed_date = parsed_date.astimezone() # convert to local aware
        
        utc_date = parsed_date.astimezone(timezone.utc)
        iso_format = utc_date.strftime("%Y-%m-%dT%H:%M:%SZ")
        
        await update.message.reply_text(f"🕒 Scheduling video for {utc_date.strftime('%Y-%m-%d %H:%M UTC')}...\nPreparing upload...", parse_mode="Markdown")
        
        import asyncio
        asyncio.create_task(_upload_youtube_task(update.message, context, fname, publish_at=iso_format))
    except Exception as e:
        await update.message.reply_text(f"❌ Could not parse that date. Please try again or type /cancel.\nExample: `2026-05-15 14:00`")
        return AWAITING_YT_DATE
        
    return ConversationHandler.END

async def cancel_yt_schedule(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Scheduling canceled.")
    return ConversationHandler.END

async def auto_create_and_upload_job(context: ContextTypes.DEFAULT_TYPE):
    """The automated cronjob that runs start-to-finish without interaction."""
    chat_id = context.job.chat_id
    
    await context.bot.send_message(chat_id=chat_id, text="🔄 [CRONJOB] Starting scheduled daily auto-upload...")
    
    gen_topic_prompt = "Generate a single random, creative, and completely unique concept for an original song. Output exactly one short sentence describing the concept (e.g. 'A cyberpunk hacker escaping a digital maze' or 'A sad robot learning to love')."
    
    try:
        topic_res = await scraper.generate_content_async(gen_topic_prompt, timeout=60)
        topic = (topic_res.get("text", "") if isinstance(topic_res, dict) else str(topic_res)).strip()
        
        await context.bot.send_message(chat_id=chat_id, text=f"💡 Auto-generated topic: {topic}")
        
        topic_line = f"The song should be about: {topic}"
        lyric_prompt = f"""You are a professional music lyricist.
Based on this musical style inspiration:
---
{SUNO_PROMPT}
---
{topic_line}
Generate ORIGINAL song lyrics in JSON format with EXACTLY these three fields:
{{
  "title": "A creative, catchy song title (max 60 chars)",
  "style": "A concise music style description for Suno AI (e.g. 'upbeat funk pop, heavy bass, energetic')",
  "lyrics": "Complete song lyrics here with labeled sections like [Verse 1], [Chorus], etc."
}}
Output ONLY the raw JSON. No markdown, no explanation, no code blocks."""

        result = await scraper.generate_content_async(lyric_prompt, timeout=120)
        raw = result.get("text", "") if isinstance(result, dict) else str(result)
        
        start_idx = raw.find('{')
        end_idx = raw.rfind('}')
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            json_str = raw[start_idx:end_idx+1]
        else:
            json_str = raw

        data = json.loads(json_str)
        title  = str(data.get("title", "Untitled")).strip()
        style  = str(data.get("style", "")).strip()
        lyrics = str(data.get("lyrics", "")).strip()
        
        _ensure_music_dir()
        safe = _safe_filename(title)
        song_dir = os.path.join(MUSIC_DIR, safe)
        os.makedirs(song_dir, exist_ok=True)
        fpath = os.path.join(song_dir, "lyrics.txt")
        with open(fpath, "w", encoding="utf-8") as f:
             json.dump({"title": title, "style": style, "lyrics": lyrics}, f, ensure_ascii=False, indent=2)

        await context.bot.send_message(chat_id=chat_id, text=f"🖼️ Auto-generating thumbnail for *{title}*...", parse_mode="Markdown")
        thumb_prompt = f"You are an expert prompt engineer. Write a 1-sentence image generation prompt for an album cover thumbnail for the song '{title}' with musical style '{style}'. Output ONLY the prompt text, no intro, no tags."
        text_result = await scraper.generate_content_async(thumb_prompt, timeout=60)
        img_prompt = text_result.get("text", "").strip()
        
        img_result = await scraper.generate_content_async(f"Create image  {img_prompt}", timeout=120)
        images = img_result.get("images", [])
        if not images:
            raise Exception("No image was returned by scraper.")
            
        import base64
        image_bytes = base64.b64decode(images[0]) if isinstance(images[0], str) else images[0]
        with open(os.path.join(song_dir, "thumbnail.jpg"), "wb") as f:
            f.write(image_bytes)

        await context.bot.send_message(chat_id=chat_id, text=f"🎶 Auto-generating Suno song for *{title}*...", parse_mode="Markdown")
        
        async def prog_cb(msg):
            if "Song requested!" in msg or "Downloading" in msg:
                await context.bot.send_message(chat_id=chat_id, text=f"_{msg}_", parse_mode='Markdown')
                
        filepath = await api.generate_suno_song(
            title=title,
            style=style,
            lyrics=lyrics,
            instrumental=False,
            user_id=chat_id,
            progress_callback=prog_cb
        )
        import shutil
        shutil.copy(filepath, os.path.join(song_dir, "song.mp3"))

        await context.bot.send_message(chat_id=chat_id, text=f"📤 Auto-uploading *{title}* to YouTube...", parse_mode="Markdown")
        
        class DummyMessage:
            async def edit_text(self, *args, **kwargs): pass
            async def reply_text(self, text, *args, **kwargs):
                await context.bot.send_message(chat_id=chat_id, text=text, parse_mode=kwargs.get('parse_mode'))
                
        dummy_message = DummyMessage()
        await _upload_youtube_task(message=dummy_message, context=context, fname=safe, publish_at=None)

    except Exception as e:
        import traceback
        traceback.print_exc()
        await context.bot.send_message(chat_id=chat_id, text=f"❌ Auto-pipeline failed: {e}")

async def start_auto_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Schedule the daily auto-pipeline."""
    chat_id = update.effective_chat.id
    if not context.args:
        await update.message.reply_text("Usage: /start_auto <HH:MM> (24-hour format, e.g., /start_auto 14:30)")
        return
        
    try:
        time_parts = context.args[0].split(':')
        hour = int(time_parts[0])
        minute = int(time_parts[1])
        
        import datetime
        import dateutil.tz
        local_tz = dateutil.tz.tzlocal()
        job_time = datetime.time(hour=hour, minute=minute, tzinfo=local_tz)
        
        current_jobs = context.job_queue.get_jobs_by_name('auto_pipeline')
        for job in current_jobs:
            job.schedule_removal()
            
        context.job_queue.run_daily(auto_create_and_upload_job, time=job_time, chat_id=chat_id, name='auto_pipeline')
        await update.message.reply_text(f"✅ Daily auto-pipeline scheduled for {hour:02d}:{minute:02d} local time.")
    except Exception as e:
        await update.message.reply_text(f"❌ Invalid format: {e}. Please use HH:MM.")

async def stop_auto_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Stop the daily auto-pipeline."""
    current_jobs = context.job_queue.get_jobs_by_name('auto_pipeline')
    if not current_jobs:
        await update.message.reply_text("No auto-pipeline is currently scheduled.")
        return
        
    for job in current_jobs:
        job.schedule_removal()
        
    await update.message.reply_text("🛑 Daily auto-pipeline stopped.")

def main():
    """Start the bot."""
    print("Starting Telegram bot...")
    
    # Create the Application and pass it your bot's token.
    application = Application.builder().token(TELEGRAM_BOT_TOKEN).post_init(post_init).post_shutdown(post_shutdown).build()

    # on different commands - answer in Telegram
    application.add_handler(CommandHandler("start_auto", start_auto_command))
    application.add_handler(CommandHandler("stop_auto", stop_auto_command))
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("star", star_command))
    application.add_handler(CommandHandler("get_channel_data", get_channel_data_command))
    application.add_handler(CommandHandler("recent_videos", get_recent_videos_command))
    application.add_handler(CommandHandler("top_videos", get_top_videos_command))
    application.add_handler(CommandHandler("all_videos", get_all_videos_command))
    application.add_handler(CommandHandler("create_video", create_video_command))
    application.add_handler(CommandHandler("downloaded_songs", list_downloaded_songs_command))
    application.add_handler(CommandHandler("ready_videos", list_ready_videos_command))
    application.add_handler(CommandHandler("imagine", imagine_command))
    application.add_handler(CommandHandler("createlyrics", createlyrics_command))
    application.add_handler(CommandHandler("givealllyrics", givealllyrics_command))
    application.add_handler(CommandHandler("gensong", gensong_command))
    application.add_handler(CommandHandler("all_song_in_suno", all_song_in_suno_command))

    # Add the general callback handler for previews. Note: ConversationHandlers get priority
    # for their own specific callback states if they are matched first.
    application.add_handler(CallbackQueryHandler(handle_preview_callback, pattern='^preview_'))
    application.add_handler(CallbackQueryHandler(handle_lyrics_callback, pattern='^(lyrics_action_|lyr_prev_|lyr_del_|lyr_gen_|lyr_yt_|thumb_|yt_now_)'))


    yt_schedule_conv_handler = ConversationHandler(
        entry_points=[CallbackQueryHandler(yt_schedule_start, pattern='^yt_sched_')],
        states={
            AWAITING_YT_DATE: [MessageHandler(filters.TEXT & ~(filters.COMMAND), yt_schedule_receive_date)],
        },
        fallbacks=[CommandHandler('cancel', cancel_yt_schedule)]
    )
    application.add_handler(yt_schedule_conv_handler)

    raw_video_conv_handler = ConversationHandler(
        entry_points=[CommandHandler('create_raw_video', create_raw_video_start)],
        states={
            # Now listens for callback queries matching "select_raw_" or "cancel_raw"
            SELECT_AUDIO_RAW: [CallbackQueryHandler(process_raw_video_selection, pattern='^(select_raw_|cancel_raw)')],
        },
        fallbacks=[CommandHandler('cancel', cancel_raw_video)]
    )
    application.add_handler(raw_video_conv_handler)

    custom_music_conv_handler = ConversationHandler(
        entry_points=[CommandHandler('create_custom_music', create_custom_music_start)],
        states={
            TITLE: [MessageHandler(filters.TEXT & ~(filters.COMMAND), custom_music_title)],
            STYLE: [MessageHandler(filters.TEXT & ~(filters.COMMAND), custom_music_style)],
            LYRICS: [MessageHandler(filters.TEXT & ~(filters.COMMAND), custom_music_lyrics)]
        },
        fallbacks=[CommandHandler('cancel', cancel_custom_music)]
    )
    application.add_handler(custom_music_conv_handler)

    # on non command i.e message - echo the message on Telegram
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    application.add_handler(MessageHandler(filters.PHOTO | filters.Document.ALL, handle_media))
    application.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_audio))

    # Run the bot until the user presses Ctrl-C
    print("Bot is polling for new messages. Press Ctrl-C to stop.")
    application.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()

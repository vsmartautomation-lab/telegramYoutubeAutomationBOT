# YT Automation

An autonomous music generation, video rendering, and YouTube scheduling Telegram Bot.

## Setup Instructions

1. **Install Dependencies:**
   Ensure you have all dependencies installed using the provided requirements file:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Environment:**
   Create and populate your `.env` file with your API keys (Gemini, Suno, Telegram API, etc.). Ensure `client_secrets.json` is present for YouTube Data API uploads. 

3. **FFmpeg Requirements:**
   FFmpeg is required for merging audio and thumbnails. It will automatically attempt to locate your system's `ffmpeg` installation. You do NOT need to download the source code locally into this folder.

## Running the Bot

Run the bot script natively:
```bash
python telegram_bot.py
```
*Note: Make sure to restart the script after any significant internal updates to reload the APScheduler job queues properly.*

## Using the Autobot

The script provides manual triggers inside your Telegram chat via the standard commands, but to access the **fully autonomous background mode**:

1. Send `/start_auto HH:MM` (using 24-hour time) in your chat.
   - *Example:* `/start_auto 14:00` kicks off the pipeline every afternoon at 2 PM.
2. The bot will randomly brainstorm an idea, write the lyrics, compile the song into an MP4, upload to YouTube immediately, and delete the temporary storage automatically.
3. Stop it at any time with `/stop_auto`.

## Logging
Every day, the system will save an interactive track record of events inside the `logs/` directory structured as `log{YYYY-MM-DD}.log`. If errors occur, monitor this folder.

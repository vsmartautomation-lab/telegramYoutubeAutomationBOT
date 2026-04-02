"""
NVIDIA MultiAPI Server
Wraps NvidiaMultiAPI in a Flask HTTP server.
Exposes OpenAI-compatible /v1/chat/completions endpoint.

Usage:
    NVIDIA_API_KEY=nvapi-xxx python nvidia_server.py              # default port 5003
    NVIDIA_API_KEY=nvapi-xxx PORT=5030 python nvidia_server.py    # custom port
"""

import os
import sys
import base64
import json
import threading
from dotenv import load_dotenv
from flask import Flask, request, jsonify

# Load environment variables robustly
base_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(base_dir)
load_dotenv(os.path.join(parent_dir, '.env'))  # fallback to parent project .env
load_dotenv(os.path.join(base_dir, '.env'))    # local scraping_servers/.env overrides

from nvidia_multiapi import NvidiaMultiAPI

app = Flask(__name__)

# Global session — initialized once on startup
session = None
session_lock = threading.Lock()


def init_session():
    """Initialize the NVIDIA API client."""
    global session
    api_key = os.environ.get("NVIDIA_API_KEY", "")
    print("[NVIDIA SERVER] Initializing NVIDIA MultiAPI client...", flush=True)
    session = NvidiaMultiAPI(api_key=api_key)
    if session.is_ready:
        print("[NVIDIA SERVER] Client ready!", flush=True)
    else:
        print("[NVIDIA SERVER] Client NOT ready — NVIDIA_API_KEY may be missing.", flush=True)


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    if session and getattr(session, "is_ready", False):
        return jsonify({"status": "ready"})
    return jsonify({"status": "not_ready", "error": "NVIDIA_API_KEY not configured"}), 503


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    """OpenAI-compatible chat completions endpoint.

    Request body:
        {
            "messages": [{"role": "user", "content": "Hello"}],
            "timeout": 120  (optional, default 120)
        }

    Response:
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "response text",
                    "images": ["base64_encoded_bytes", ...]
                }
            }]
        }
    """
    if not session or not getattr(session, "is_ready", False):
        return jsonify({
            "error": {"message": "NVIDIA API not ready. Check /health.", "type": "server_error"}
        }), 503

    data = request.get_json(force=True, silent=True) or {}
    messages = data.get("messages", [])
    timeout = data.get("timeout", 120)

    # Extract the last user message as the prompt
    prompt = ""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            prompt = msg.get("content", "")
            break

    if not prompt:
        return jsonify({
            "error": {"message": "No user message found in 'messages' array.", "type": "invalid_request"}
        }), 400

    # Run synchronously with lock (NVIDIA API calls are quick but thread-safe)
    with session_lock:
        result = session.generate_content_sync(prompt, timeout=timeout)

    text = result.get("text", "")
    raw_images = result.get("images", [])

    # Encode image bytes to base64 strings for JSON transport
    images_b64 = []
    for img_bytes in raw_images:
        if isinstance(img_bytes, bytes):
            images_b64.append(base64.b64encode(img_bytes).decode("utf-8"))

    return jsonify({
        "choices": [{
            "message": {
                "role": "assistant",
                "content": text,
                "images": images_b64,
            }
        }]
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    init_session()
    print(f"[NVIDIA SERVER] Starting on port {port}...", flush=True)
    app.run(host="0.0.0.0", port=port, threaded=True)

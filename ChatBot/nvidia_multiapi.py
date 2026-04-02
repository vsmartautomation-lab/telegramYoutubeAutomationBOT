"""
NVIDIA MultiAPI Module
Uses different NVIDIA API endpoints for different tasks:
  - Text / Reasoning: sarvam-m model via OpenAI-compatible chat completions
  - Image Generation:  Stable Diffusion XL via OpenAI-compatible images API
"""

import os
import base64
import asyncio
import requests
from openai import OpenAI


class NvidiaMultiAPI:
    """Multi-purpose NVIDIA API client using different models per task."""

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("NVIDIA_API_KEY", "")
        if not self.api_key:
            print("[NVIDIA] WARNING: NVIDIA_API_KEY not set.", flush=True)

        # OpenAI-compatible client for text generation
        self.text_client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=self.api_key,
        )

        self.is_ready = bool(self.api_key)
        self.text_model = "sarvamai/sarvam-m"

    # ──────────────────────────────────────────────────────────────────────────
    # Text Generation (sarvam-m)
    # ──────────────────────────────────────────────────────────────────────────
    def generate_text_sync(self, prompt: str, system: str = "You are a helpful AI assistant.",
                           timeout: int = 120) -> dict:
        """Generate text using sarvam-m. Returns {text, images=[]}."""
        try:
            completion = self.text_client.chat.completions.create(
                model=self.text_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.5,
                top_p=1,
                max_tokens=16384,
                stream=False,
            )
            text = completion.choices[0].message.content or ""
            
            # The sarvam-m model outputs reasoning traces at the beginning
            # but often OMITS the opening <think> tag, and only provides </think>.
            # We must strip everything before and including </think> if it exists.
            if "</think>" in text:
                text = text.split("</think>", 1)[-1].strip()
            # Also fallback to our old regex just in case it ever outputs proper tags
            import re
            text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
            
            return {"text": text, "images": []}
        except Exception as e:
            print(f"[NVIDIA] Text generation error: {e}", flush=True)
            return {"text": f"Error: {e}", "images": []}

    # ──────────────────────────────────────────────────────────────────────────
    # Image Generation (OpenAI-compatible images/generations endpoint)
    # ──────────────────────────────────────────────────────────────────────────
    def generate_image_sync(self, prompt: str) -> dict:
        """Generate image via NVIDIA's SD3 Medium API. Returns {text, images}."""
        try:
            print(f"[NVIDIA] Generating image: {prompt[:80]!r}", flush=True)

            url = "https://ai.api.nvidia.com/v1/genai/stabilityai/stable-diffusion-3-medium"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json",
                "Content-Type": "application/json",
            }
            payload = {"prompt": prompt}

            # Run HTTP POST request
            response = requests.post(url, headers=headers, json=payload, timeout=60)
            
            if response.status_code != 200:
                print(f"[NVIDIA] Image API HTTP {response.status_code}: {response.text[:200]}", flush=True)
                return {"text": f"Error: Image API returned {response.status_code}", "images": []}

            data = response.json()
            image_b64 = data.get("image")
            
            if image_b64:
                print(f"[NVIDIA] Image generated successfully.", flush=True)
                image_bytes = base64.b64decode(image_b64)
                return {"text": "", "images": [image_bytes]}
            else:
                print("[NVIDIA] Image API returned no image data.", flush=True)
                return {"text": "Image generated but could not decode the response.", "images": []}

        except Exception as e:
            print(f"[NVIDIA] Image generation error: {e}", flush=True)
            return {"text": f"Error generating image: {e}", "images": []}

    # ──────────────────────────────────────────────────────────────────────────
    # Smart dispatch: auto-detect whether to generate text or image
    # ──────────────────────────────────────────────────────────────────────────
    def generate_content_sync(self, prompt: str, timeout: int = 120) -> dict:
        """Auto-detect task: if prompt looks like image generation, use FLUX.1,
        otherwise use sarvam-m for text."""
        prompt_lower = prompt.lower()
        image_triggers = [
            "generate an image", "create an image", "draw ", "paint ",
            "make an image", "generate image", "create image",
            "imagine ", "/imagine",
        ]
        if any(trigger in prompt_lower for trigger in image_triggers):
            # Strip the trigger prefix for a cleaner prompt to FLUX
            clean_prompt = prompt
            for prefix in ["Generate an image of: ", "Generate an image of:",
                           "Create an image of: ", "generate an image of: "]:
                if prompt.startswith(prefix):
                    clean_prompt = prompt[len(prefix):]
                    break
            return self.generate_image_sync(clean_prompt)
        else:
            return self.generate_text_sync(prompt)

    # ──────────────────────────────────────────────────────────────────────────
    # Async wrappers (called from telegram_bot.py)
    # ──────────────────────────────────────────────────────────────────────────
    async def generate_content_async(self, prompt: str, timeout: int = 120) -> dict:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, lambda: self.generate_content_sync(prompt, timeout)
        )

    def close(self):
        """No persistent resources to close."""
        pass

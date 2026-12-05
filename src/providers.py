"""One adapter per model. Every adapter exposes:

    adapter = Cls().load()
    text = adapter.generate(image_path, prompt)

API keys are read from environment variables (see .env.example). Open-source models
need a GPU and the extra packages listed in notebooks/02_run_opensource.ipynb.
"""
import base64
import os
import time
from pathlib import Path

from config import config


def load_image_payload(image_path, max_side=None):
    """Return (bytes, media_type). A .jpg sibling is preferred when present (smaller upload).

    With max_side set, an image whose longest side is larger is scaled down (Lanczos, aspect
    ratio kept) and returned as PNG. Claude rejects very large images, so its adapter uses 4000.
    """
    p = Path(image_path)
    jpg = p.with_suffix(".jpg")
    if jpg.exists():
        p = jpg
    if max_side:
        from io import BytesIO
        from PIL import Image
        im = Image.open(p)
        if max(im.size) > max_side:
            scale = max_side / max(im.size)
            im = im.convert("RGB").resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
            buf = BytesIO()
            im.save(buf, format="PNG")
            return buf.getvalue(), "image/png"
    media = "image/jpeg" if p.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    return p.read_bytes(), media


def _retry(fn, attempts=3, base_delay=5):
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # provider errors vary widely; surface the last one
            last = e
            time.sleep(base_delay * (i + 1))
    raise last


# ---------------------------------------------------------------- frontier --
class ClaudeOpus:
    model_version = "claude-opus-4-8"

    def load(self):
        import anthropic
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"].strip(), timeout=60.0)
        return self

    def generate(self, image_path, prompt):
        data, media = load_image_payload(image_path, max_side=4000)
        b64 = base64.b64encode(data).decode()

        def call():
            r = self.client.messages.create(
                model=self.model_version, max_tokens=config.MAX_NEW_TOKENS, temperature=config.TEMPERATURE,
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": media, "data": b64}},
                    {"type": "text", "text": prompt}]}])
            return next((b.text for b in r.content if b.type == "text"), "").strip()
        return _retry(call)


class ClaudeSonnet(ClaudeOpus):
    model_version = "claude-sonnet-5"


class GPT5:
    model_version = "gpt-5.4"

    def load(self):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"].strip())
        return self

    def generate(self, image_path, prompt):
        data, media = load_image_payload(image_path)
        b64 = base64.b64encode(data).decode()
        r = self.client.chat.completions.create(
            model=self.model_version, temperature=config.TEMPERATURE,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{media};base64,{b64}"}}]}])
        return r.choices[0].message.content.strip()


class GPT4o(GPT5):
    """Legacy baseline, kept for cross-study comparability."""
    model_version = "gpt-4o-2024-11-20"


# ------------------------------------------------------------- open-source --
def _dtype():
    import torch
    return torch.bfloat16


def free_gpu():
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()


class _HFGenerate:
    """Shared decode step for processor-based vision-language models (greedy)."""

    def _decode(self, inputs):
        out = self.model.generate(**inputs, max_new_tokens=config.MAX_NEW_TOKENS, do_sample=False)
        trimmed = out[:, inputs.input_ids.shape[1]:]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


class Qwen3VL(_HFGenerate):
    model_version = "Qwen/Qwen3-VL-2B-Instruct"

    def load(self):
        from transformers import AutoProcessor
        try:
            from transformers import Qwen3VLForConditionalGeneration as M
        except Exception:
            from transformers import AutoModelForImageTextToText as M
        self.model = M.from_pretrained(self.model_version, torch_dtype=_dtype(),
                                       device_map="auto", trust_remote_code=True).eval()
        self.processor = AutoProcessor.from_pretrained(self.model_version, trust_remote_code=True)
        return self

    def generate(self, image_path, prompt):
        from qwen_vl_utils import process_vision_info
        messages = [{"role": "user", "content": [
            {"type": "image", "image": str(image_path)}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        imgs, vids = process_vision_info(messages)
        inputs = self.processor(text=[text], images=imgs, videos=vids,
                                padding=True, return_tensors="pt").to(self.model.device)
        return self._decode(inputs)


class PaddleOCRVL(_HFGenerate):
    model_version = "PaddlePaddle/PaddleOCR-VL"

    @staticmethod
    def _patch_rope():
        """PaddleOCR-VL needs a default RoPE initialiser that transformers 5.x no longer registers."""
        import torch
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
        if "default" in ROPE_INIT_FUNCTIONS:
            return

        def default_rope(config, device, seq_len=None, **kwargs):
            base = getattr(config, "rope_theta", 10000.0)
            dim = getattr(config, "rope_dim", None) or config.hidden_size // config.num_attention_heads
            inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).float().to(device) / dim))
            return inv_freq, 1.0

        ROPE_INIT_FUNCTIONS["default"] = default_rope

    def load(self):
        from transformers import AutoModelForCausalLM, AutoProcessor
        self._patch_rope()
        self.model = AutoModelForCausalLM.from_pretrained(self.model_version, torch_dtype=_dtype(),
                                                          device_map="auto", trust_remote_code=True).eval()
        self.processor = AutoProcessor.from_pretrained(self.model_version, trust_remote_code=True)
        return self

    def generate(self, image_path, prompt):
        from PIL import Image
        img = Image.open(image_path).convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[img], return_tensors="pt").to(self.model.device)
        return self._decode(inputs)


class OlmOCR(_HFGenerate):
    """allenai/olmOCR-7B, a Qwen2-VL based OCR model."""
    model_version = "allenai/olmOCR-7B-0225-preview"

    def load(self):
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_version, torch_dtype=_dtype(), device_map="auto").eval()
        self.processor = AutoProcessor.from_pretrained(self.model_version)
        return self

    def generate(self, image_path, prompt):
        from PIL import Image
        img = Image.open(image_path).convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[img], return_tensors="pt").to(self.model.device)
        return self._decode(inputs)


FRONTIER = {"claude_opus": ClaudeOpus, "claude_sonnet": ClaudeSonnet, "gpt5": GPT5,
            "gpt4o": GPT4o}
OPENSOURCE = {"qwen3_vl": Qwen3VL, "paddleocr_vl": PaddleOCRVL, "olmocr": OlmOCR}

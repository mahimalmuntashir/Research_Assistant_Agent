from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import requests


@dataclass
class LLMConfig:
    nvidia_enabled: bool = True
    nvidia_api_key: str = ""
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_model: str = "z-ai/glm-5.1"
    nvidia_timeout: int = 120
    nvidia_max_tokens: int = 1600
    nvidia_temperature: float = 0.15

    local_enabled: bool = True
    local_model: str = "google/gemma-2-2b-it"
    local_timeout: int = 240
    local_max_new_tokens: int = 900
    local_temperature: float = 0.2
    hf_token: str = ""


class NvidiaNIMLLM:
    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        self.last_error: str = ""

    def backend_name(self) -> str:
        return f"NVIDIA NIM ({self.config.nvidia_model})"

    def is_configured(self) -> bool:
        return bool(self.config.nvidia_enabled and self.config.nvidia_api_key.strip())

    def status_message(self) -> str:
        if not self.config.nvidia_enabled:
            return "NVIDIA model is disabled in configuration."
        if self.config.nvidia_api_key.strip():
            return f"Ready to use {self.config.nvidia_model} via NVIDIA NIM."
        return "NVIDIA API key not set. The agent will skip NVIDIA and use the fallback model instead."

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.15,
        max_tokens: int = 1600,
    ) -> Optional[str]:
        if not self.is_configured():
            self.last_error = "NVIDIA API key not configured."
            return None

        url = self.config.nvidia_base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.config.nvidia_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": max(0.0, min(1.0, temperature)),
            "max_tokens": min(max_tokens, self.config.nvidia_max_tokens),
            "stream": False,
        }
        headers = {
            "Authorization": f"Bearer {self.config.nvidia_api_key.strip()}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

        try:
            response = requests.post(url, json=payload, headers=headers, timeout=self.config.nvidia_timeout)
            response.raise_for_status()
            data = response.json()
            choices = data.get("choices") or []
            if not choices:
                self.last_error = "NVIDIA API returned no choices."
                return None
            message = choices[0].get("message") or {}
            content = _normalize_response_content(message.get("content"))
            if not content:
                self.last_error = "NVIDIA API returned an empty response."
                return None
            self.last_error = ""
            return content
        except Exception as exc:  # pragma: no cover - depends on live API/network
            self.last_error = str(exc)
            return None


class LocalGemmaLLM:
    """Lazy local Gemma fallback.

    The model is loaded only when needed. If loading or generation fails,
    the agent falls back to extractive mode instead of crashing.
    """

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        self.last_error: str = ""
        self._load_attempted = False
        self._model = None
        self._tokenizer = None

    def backend_name(self) -> str:
        return f"Local Gemma ({self.config.local_model})"

    def is_configured(self) -> bool:
        return bool(self.config.local_enabled)

    def status_message(self) -> str:
        if not self.config.local_enabled:
            return "Local Gemma fallback is disabled."
        if self._model is not None and self._tokenizer is not None:
            return f"Loaded fallback model {self.config.local_model}."
        if self._load_attempted and self.last_error:
            return f"Local fallback unavailable. Error: {self.last_error}"
        return f"Fallback model configured as {self.config.local_model}. It will load on the first fallback synthesis request."

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 1400,
    ) -> Optional[str]:
        if not self._ensure_loaded():
            return None

        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            if hasattr(self._tokenizer, "apply_chat_template"):
                prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                prompt = (
                    "System:\n" + system_prompt.strip() + "\n\n"
                    "User:\n" + user_prompt.strip() + "\n\nAssistant:\n"
                )

            inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
            model_device = getattr(self._model, "device", None)
            if model_device is not None:
                inputs = {key: value.to(model_device) for key, value in inputs.items()}

            generate_kwargs = {
                **inputs,
                "max_new_tokens": min(max_tokens, self.config.local_max_new_tokens),
                "do_sample": temperature > 0,
                "temperature": max(temperature, 0.01),
                "top_p": 0.9,
                "pad_token_id": self._tokenizer.eos_token_id,
                "eos_token_id": self._tokenizer.eos_token_id,
            }
            outputs = self._model.generate(**generate_kwargs)
            prompt_len = inputs["input_ids"].shape[1]
            new_tokens = outputs[0][prompt_len:]
            content = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            if not content:
                self.last_error = "Empty response returned by the local Gemma model."
                return None
            self.last_error = ""
            return content
        except Exception as exc:  # pragma: no cover - depends on local model availability
            self.last_error = str(exc)
            return None

    def _ensure_loaded(self) -> bool:
        if not self.config.local_enabled:
            return False
        if self._model is not None and self._tokenizer is not None:
            return True
        if self._load_attempted:
            return False

        self._load_attempted = True
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            load_kwargs = {
                "torch_dtype": dtype,
                "token": self.config.hf_token or None,
            }
            if torch.cuda.is_available():
                load_kwargs["device_map"] = "auto"
            self._tokenizer = AutoTokenizer.from_pretrained(self.config.local_model, token=self.config.hf_token or None)
            self._model = AutoModelForCausalLM.from_pretrained(self.config.local_model, **load_kwargs)
            if not torch.cuda.is_available():
                self._model.to("cpu")
            self.last_error = ""
            return True
        except Exception as exc:  # pragma: no cover - depends on local setup
            self.last_error = str(exc)
            self._model = None
            self._tokenizer = None
            return False


class ResearchAgentLLM:
    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        self.nvidia = NvidiaNIMLLM(self.config)
        self.local = LocalGemmaLLM(self.config)
        self.last_error: str = ""
        self.last_backend: str = ""

    def backend_name(self) -> str:
        if self.last_backend:
            return self.last_backend
        if self.nvidia.is_configured():
            return f"NVIDIA NIM ({self.config.nvidia_model})"
        if self.local.is_configured():
            return f"Local fallback ({self.config.local_model})"
        return "Extractive mode only"

    def is_available(self) -> bool:
        return self.nvidia.is_configured() or self.local.is_configured()

    def status_message(self) -> str:
        parts = [
            "Priority order: NVIDIA NIM first, local Gemma second, extractive synthesis last.",
            self.nvidia.status_message(),
            self.local.status_message(),
        ]
        return " ".join(parts)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.15,
        max_tokens: int = 1600,
    ) -> Optional[str]:
        if self.nvidia.is_configured():
            content = self.nvidia.complete(system_prompt, user_prompt, temperature=temperature, max_tokens=max_tokens)
            if content:
                self.last_backend = self.nvidia.backend_name()
                self.last_error = ""
                return content
            self.last_error = self.nvidia.last_error

        if self.local.is_configured():
            content = self.local.complete(system_prompt, user_prompt, temperature=temperature, max_tokens=max_tokens)
            if content:
                self.last_backend = self.local.backend_name()
                self.last_error = ""
                return content
            self.last_error = self.local.last_error

        self.last_backend = "Extractive mode"
        return None


def _normalize_response_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        return "\n".join(part for part in parts if part).strip()
    return ""

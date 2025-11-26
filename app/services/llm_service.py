from __future__ import annotations

from typing import Iterable, Dict, Optional
import logging
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class LLMService:
    """Manages multiple local LLMs under models/llm.

    Expected folder structure:

    models/llm/
        phi3/
        deepseek/
        llama3/
        tinyllama/

    You choose the model with the `model` field on requests.
    """

    def __init__(self) -> None:
        self.models_root: Path = settings.llm_models_root
        self.default_model: str = settings.llm_default_model
        self._tokenizers: Dict[str, AutoTokenizer] = {}
        self._models: Dict[str, AutoModelForCausalLM] = {}

    def _resolve_model_path(self, name: str) -> Path:
        path = self.models_root / name
        if not path.exists():
            raise FileNotFoundError(
                f"LLM model '{name}' not found at {path}. Ensure you downloaded weights."
            )
        return path

    def _get_device(self) -> str:
        if settings.device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        return settings.device

    def _get_model(self, name: Optional[str]):
        if not name:
            name = self.default_model
        name = name.strip()

        if name in self._models:
            return self._tokenizers[name], self._models[name]

        model_path = self._resolve_model_path(name)
        device = self._get_device()
        logger.info("Loading LLM '%s' from %s on device %s", name, model_path, device)

        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )

        model.to(device)

        self._tokenizers[name] = tokenizer
        self._models[name] = model
        return tokenizer, model

    def _build_prompt(self, system: str, user: str) -> str:
        # Simple generic chat-format prompt that works reasonably with most instruct models
        return f"<|system|>\n{system}\n<|user|>\n{user}\n<|assistant|>\n"

    def _run_generation(
        self,
        model_name: Optional[str],
        prompt: str,
        stream: bool = False,
    ) -> Iterable[str] | str:
        try:
            tokenizer, model = self._get_model(model_name)
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to load LLM '%s': %s", model_name, exc)
            return f"[LLM ERROR] {exc}"

        device = next(model.parameters()).device
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        input_len = inputs["input_ids"].shape[1]
        max_new_tokens = settings.max_new_tokens

        if not stream:
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=settings.temperature,
            )
            gen_ids = outputs[0][input_len:]
            text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            return text.strip()
        else:
            streamer = TextIteratorStreamer(tokenizer, skip_special_tokens=True)
            generate_kwargs = dict(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=settings.temperature,
                streamer=streamer,
            )

            import threading

            thread = threading.Thread(target=model.generate, kwargs=generate_kwargs)
            thread.start()
            for new_text in streamer:
                yield new_text

    def _reflective_answer(
        self,
        model_name: Optional[str],
        system: str,
        user: str,
        stream: bool = False,
    ) -> Iterable[str] | str:
        base_prompt = self._build_prompt(system, user)
        draft = self._run_generation(model_name, base_prompt, stream=False)

        critique_system = (
            "You are a critical reviewer. Evaluate the following answer carefully, "
            "pointing out logical flaws, missing steps, and ways to improve clarity. "
            "Respond with a bullet list."
        )
        critique_prompt = self._build_prompt(
            critique_system,
            f"Question:\n{user}\n\nDraft answer:\n{draft}\n\nCritique:",
        )
        critique = self._run_generation(model_name, critique_prompt, stream=False)

        final_system = (
            "You are a careful, step-by-step reasoner. Use the critique to improve the answer. "
            "Produce a final response that is clear, logically sound, and complete."
        )
        final_prompt = self._build_prompt(
            final_system,
            f"Question:\n{user}\n\nDraft answer:\n{draft}\n\nCritique:\n{critique}\n\nFinal improved answer:",
        )
        return self._run_generation(model_name, final_prompt, stream=stream)

    # Public methods

    def chat(self, prompt: str, model: Optional[str], stream: bool = False):
        system = "You are a helpful, general-purpose AI assistant."
        return self._reflective_answer(model, system, prompt, stream)

    def math(self, problem: str, model: Optional[str], stream: bool = False):
        system = (
            "You are an expert mathematician. Solve the problem step-by-step, "
            "show each reasoning step, and verify the final answer."
        )
        return self._reflective_answer(model, system, problem, stream)

    def research(
        self,
        topic: str,
        style: str,
        length: str,
        model: Optional[str],
        stream: bool = False,
    ):
        system = (
            "You are an expert research writer. Produce structured, well-argued content "
            f"in a {style} tone. Target length: {length}. Include headings."
        )
        return self._reflective_answer(model, system, topic, stream)

    def generate(
        self,
        prompt: str,
        tone: Optional[str],
        fmt: Optional[str],
        model: Optional[str],
        stream: bool = False,
    ):
        tone_str = f"Tone: {tone}." if tone else ""
        fmt_str = f"Format: {fmt}." if fmt else ""
        system = (
            "You are a professional writer. Produce polished, engaging content. "
            f"{tone_str} {fmt_str}"
        )
        return self._reflective_answer(model, system, prompt, stream)

    def code(
        self,
        instruction: str,
        language: Optional[str],
        refactor: bool,
        review: bool,
        model: Optional[str],
        stream: bool = False,
    ):
        mode = "code generation and explanation"
        if refactor:
            mode = "refactoring existing code for clarity, performance, and readability"
        if review:
            mode = "code review with inline comments and suggestions"
        lang_str = f"Language: {language}." if language else ""
        system = (
            "You are a senior software engineer. Perform "
            f"{mode}. {lang_str} Respond with SUMMARY, CODE, and NOTES sections."
        )
        return self._reflective_answer(model, system, instruction, stream)

    def list_models(self):
        """Return a list of available local LLM model folders under models/llm."""
        if not self.models_root.exists():
            return []
        return sorted(
            [
                p.name
                for p in self.models_root.iterdir()
                if p.is_dir() and (p / "config.json").exists()
            ]
        )

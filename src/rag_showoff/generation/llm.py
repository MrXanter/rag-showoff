"""Backend-agnostic LangChain Runnable for grounded generation.

``GroundedLLM`` is a custom :class:`langchain_core.runnables.Runnable` with
both blocking (:meth:`invoke`) and streaming (:meth:`stream`) interfaces.

* :class:`StubLLM` -- deterministic, offline implementation for tests.
* :class:`TransformersLLM` -- local Hugging Face implementation for the
  ZeroGPU Space (Qwen3.5-9B via ``AutoProcessor`` +
  ``AutoModelForImageTextToText``; lazy imports keep tests GPU-free).
"""

from __future__ import annotations

import logging
import threading
from abc import abstractmethod
from collections.abc import Callable, Iterator
from typing import Any, ClassVar

from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.runnables import RunnableConfig, RunnableSerializable
from pydantic import ConfigDict, Field

logger = logging.getLogger(__name__)

DEFAULT_STUB_RESPONSE = "I cannot answer this question based on the provided sources."


class GroundedLLM(RunnableSerializable[list[BaseMessage], AIMessage]):
    """Abstract chat-generation backend exposed as a LangChain Runnable."""

    model_config: ClassVar[ConfigDict] = ConfigDict(arbitrary_types_allowed=True)

    @abstractmethod
    def generate(self, messages: list[BaseMessage]) -> str:
        """Return the full model completion for ``messages``."""

    def stream_generate(self, messages: list[BaseMessage]) -> Iterator[str]:
        """Yield incremental text chunks (default: one chunk from ``generate``)."""
        yield self.generate(messages)

    def invoke(
        self,
        input: list[BaseMessage],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        del config, kwargs
        return AIMessage(content=self.generate(input))

    def stream(
        self,
        input: list[BaseMessage],
        config: RunnableConfig | None = None,
        **kwargs: Any | None,
    ) -> Iterator[AIMessageChunk]:
        del config, kwargs
        for piece in self.stream_generate(input):
            if piece:
                yield AIMessageChunk(content=piece)


class StubLLM(GroundedLLM):
    """Deterministic offline LLM for tests (fixed text or callable)."""

    response: str | Callable[[list[BaseMessage]], str] = DEFAULT_STUB_RESPONSE
    stream_chunk_size: int = Field(default=12, gt=0)
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    def generate(self, messages: list[BaseMessage]) -> str:
        self.calls.append(list(messages))
        if callable(self.response):
            return self.response(messages)
        return self.response

    def stream_generate(self, messages: list[BaseMessage]) -> Iterator[str]:
        text = self.generate(messages)
        for start in range(0, len(text), self.stream_chunk_size):
            yield text[start : start + self.stream_chunk_size]


class TransformersLLM(GroundedLLM):
    """Local Hugging Face causal/VLM generator used on the Space."""

    model_id: str = "Qwen/Qwen3.5-9B"
    revision: str = "main"
    device: str = "cuda"
    max_new_tokens: int = Field(default=400, gt=0)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    trust_remote_code: bool = True

    def __init__(self, **data: Any) -> None:
        super().__init__(**data)
        self._processor: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._load()

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._torch = torch
        logger.info("Loading %s (revision=%s) on %s ...", self.model_id, self.revision, self.device)
        self._processor = AutoProcessor.from_pretrained(  # type: ignore[no-untyped-call]
            self.model_id,
            revision=self.revision,
            trust_remote_code=self.trust_remote_code,
        )
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            revision=self.revision,
            trust_remote_code=self.trust_remote_code,
            torch_dtype=dtype,
            attn_implementation="sdpa",
        ).to(self.device)
        self._model.eval()
        logger.info("%s loaded on %s", self.model_id, self.device)

    @staticmethod
    def _role(message: BaseMessage) -> str:
        if message.type == "system":
            return "system"
        if message.type == "human":
            return "user"
        if message.type == "ai":
            return "assistant"
        return "user"

    def _chat(self, messages: list[BaseMessage]) -> list[dict[str, str]]:
        return [
            {"role": self._role(message), "content": str(message.content)} for message in messages
        ]

    def _prepare_inputs(self, messages: list[BaseMessage]) -> dict[str, Any]:
        chat = self._chat(messages)
        prompt = self._processor.apply_chat_template(
            chat,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._processor(
            text=[prompt],
            return_tensors="pt",
            padding=True,
        )
        return {key: value.to(self.device) for key, value in inputs.items()}

    def _generation_kwargs(self, **extra: Any) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
        }
        if self.temperature > 0:
            kwargs["temperature"] = self.temperature
        kwargs.update(extra)
        return kwargs

    def generate(self, messages: list[BaseMessage]) -> str:
        inputs = self._prepare_inputs(messages)
        with self._torch.no_grad():
            output = self._model.generate(
                **inputs,
                **self._generation_kwargs(),
            )
        prompt_length = int(inputs["input_ids"].shape[1])
        generated = output[0][prompt_length:]
        return str(self._processor.decode(generated, skip_special_tokens=True)).strip()

    def stream_generate(self, messages: list[BaseMessage]) -> Iterator[str]:
        from transformers import TextIteratorStreamer

        inputs = self._prepare_inputs(messages)
        streamer = TextIteratorStreamer(
            self._processor.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        kwargs = {**inputs, **self._generation_kwargs(streamer=streamer)}

        def _run() -> None:
            with self._torch.no_grad():
                self._model.generate(**kwargs)

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        try:
            yield from streamer
        finally:
            thread.join()


def load_llm(
    model_id: str | None = None,
    revision: str | None = None,
    device: str | None = None,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
) -> TransformersLLM:
    """Construct the local Space LLM from config defaults."""
    from rag_showoff.config import get_settings

    settings = get_settings()
    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    return TransformersLLM(
        model_id=model_id or settings.llm_id,
        revision=revision or settings.llm_revision,
        device=device,
        max_new_tokens=max_new_tokens or settings.max_new_tokens,
        temperature=settings.temperature if temperature is None else temperature,
    )

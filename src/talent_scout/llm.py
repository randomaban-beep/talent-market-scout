"""LLM access with retry + fallback model for malformed structured output."""
from __future__ import annotations

import logging
from typing import Type, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from . import config

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    pass


def chat_model(model: str | None = None, temperature: float = 0.0) -> ChatOpenAI:
    return ChatOpenAI(model=model or config.OPENAI_MODEL, temperature=temperature, timeout=60, max_retries=2)


def structured(schema: Type[T], system: str, user: str) -> T:
    """Call the model with a Pydantic schema. Try primary twice, then the fallback model once."""
    last: Exception | None = None
    for model in (config.OPENAI_MODEL, config.OPENAI_MODEL, config.OPENAI_FALLBACK_MODEL):
        try:
            out = chat_model(model).with_structured_output(schema).invoke(
                [SystemMessage(content=system), HumanMessage(content=user)]
            )
            if out is None:
                raise ValueError("empty structured output")
            return out if isinstance(out, schema) else schema.model_validate(out)
        except Exception as e:  # noqa: BLE001 - any provider/validation error triggers retry
            last = e
            log.warning("structured(%s) failed on %s: %s", schema.__name__, model, e)
    raise StructuredOutputError(f"{schema.__name__}: {last}")

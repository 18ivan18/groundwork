"""conf/models.yaml: the providers, the models on them, each task's chain and the retry policy."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from groundwork.config import Settings
from groundwork.llm.anthropic_client import AnthropicClient
from groundwork.llm.base import LLMClient
from groundwork.llm.openai_compatible import OpenAICompatibleClient
from groundwork.llm.pricing import Price
from groundwork.llm.resilient import ResilientLLM, RetryPolicy, Route

logger = logging.getLogger(__name__)

Task = Literal["answer", "rewrite", "route", "contextualize", "judge", "agent"]
TASKS: tuple[Task, ...] = ("answer", "rewrite", "route", "contextualize", "judge", "agent")


class _Strict(BaseModel):
    # A misspelt key in a reviewed config file should fail, not be ignored.
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProviderConfig(_Strict):
    kind: Literal["openai_compatible", "anthropic"]
    base_url: str | None = None
    # The name of the setting in .env that holds the key; null for a provider that needs none.
    api_key: str | None = None
    temperature: float | None = None


class PriceConfig(_Strict):
    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cache_read: float | None = Field(default=None, ge=0)
    cache_write: float | None = Field(default=None, ge=0)


class ModelConfig(_Strict):
    provider: str
    model: str
    structured: Literal["native", "tool"] = "native"
    price: PriceConfig | None = None


class RetryConfig(_Strict):
    max_attempts: int = Field(default=3, ge=1)
    base_delay_seconds: float = Field(default=1.0, ge=0)
    max_delay_seconds: float = Field(default=20.0, ge=0)


class ModelsConfig(_Strict):
    providers: dict[str, ProviderConfig]
    models: dict[str, ModelConfig]
    tasks: dict[Task, list[str]]
    retry: RetryConfig = RetryConfig()
    request_token_budget: int = Field(default=30000, gt=0)

    @model_validator(mode="after")
    def check_references(self) -> "ModelsConfig":
        for name, model in self.models.items():
            if model.provider not in self.providers:
                raise ValueError(f"Model {name} names an unknown provider: {model.provider}")
        for task, chain in self.tasks.items():
            for name in chain:
                if name not in self.models:
                    raise ValueError(f"Task {task} names an unknown model: {name}")
        for provider in self.providers.values():
            if provider.kind == "openai_compatible" and not provider.base_url:
                raise ValueError("An openai_compatible provider needs base_url")
        return self


def load_models(path: Path) -> ModelsConfig:
    with path.open(encoding="utf-8") as file:
        return ModelsConfig.model_validate(yaml.safe_load(file))


def _api_key(settings: Settings, setting: str) -> str:
    value = getattr(settings, setting.lower(), None)
    if not isinstance(value, SecretStr):
        raise ValueError(f"conf/models.yaml names {setting}, which is not an API key setting")
    return value.get_secret_value()


def _client(name: str, provider: ProviderConfig, key: str, timeout: float) -> LLMClient:
    if provider.kind == "anthropic":
        return AnthropicClient(key, timeout=timeout, provider=name)
    assert provider.base_url is not None
    return OpenAICompatibleClient(
        provider.base_url, key, temperature=provider.temperature, timeout=timeout, provider=name
    )


@dataclass(frozen=True)
class LLMRouter:
    """Each task's LLM. Built once at startup; the clients inside hold connection pools."""

    tasks: Mapping[str, ResilientLLM]
    request_token_budget: int

    def for_task(self, task: Task) -> ResilientLLM:
        llm = self.tasks.get(task)
        if llm is None:
            raise ValueError(
                f"No model is available for the {task} task: give one of its models' providers "
                "an API key in .env, or change its chain in conf/models.yaml."
            )
        return llm


def build_router(config: ModelsConfig, settings: Settings) -> LLMRouter:
    """Models whose provider has no key are left out of every chain, with a warning, so the app
    still runs on the providers that do. A task left with no model fails when it is used."""
    clients: dict[str, LLMClient] = {}
    for name, provider in config.providers.items():
        key = _api_key(settings, provider.api_key) if provider.api_key else ""
        if provider.api_key and not key:
            logger.warning("No %s in .env: models on %s are skipped", provider.api_key, name)
            continue
        clients[name] = _client(name, provider, key, settings.llm_timeout_seconds)

    retry = RetryPolicy(**config.retry.model_dump())
    tasks: dict[str, ResilientLLM] = {}
    for task, chain in config.tasks.items():
        routes = [
            Route(
                clients[model.provider],
                model.model,
                Price(**model.price.model_dump()) if model.price else None,
                native_structured=model.structured == "native",
                name=name,
            )
            for name in chain
            if (model := config.models[name]).provider in clients
        ]
        if routes:
            tasks[task] = ResilientLLM(task, routes, retry=retry)
    return LLMRouter(tasks, config.request_token_budget)

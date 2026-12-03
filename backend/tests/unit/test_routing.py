"""conf/models.yaml: loading, validation and building each task's chain."""

from pathlib import Path

import pytest
import yaml
from pydantic import SecretStr, ValidationError

from groundwork.config import Settings
from groundwork.llm.routing import TASKS, ModelsConfig, build_router, load_models

CONFIG = Path("conf/models.yaml")


def settings(**keys: str) -> Settings:
    return Settings(_env_file=None, **{k: SecretStr(v) for k, v in keys.items()})


def test_the_shipped_config_loads_and_covers_every_task() -> None:
    config = load_models(CONFIG)

    assert set(config.tasks) == set(TASKS)
    for name, model in config.models.items():
        assert model.price is not None, f"{name} has no price"


def test_models_without_a_key_are_left_out() -> None:
    router = build_router(load_models(CONFIG), settings(llm_api_key="groq-key"))

    answer = router.for_task("answer")
    assert [route.name for route in answer.chain] == ["groq-large", "groq-small"]
    assert answer.chain[0].client.provider == "groq"
    assert answer.chain[0].price is not None


def test_a_task_with_no_model_left_fails_when_used() -> None:
    router = build_router(load_models(CONFIG), settings())

    with pytest.raises(ValueError, match="No model is available for the answer task"):
        router.for_task("answer")


def test_a_key_turns_its_provider_on() -> None:
    router = build_router(load_models(CONFIG), settings(llm_api_key="g", anthropic_api_key="a"))

    assert [r.name for r in router.for_task("answer").chain] == [
        "groq-large", "groq-small", "anthropic-large",
    ]  # fmt: skip


def raw_config() -> dict[str, object]:
    loaded: dict[str, object] = yaml.safe_load(CONFIG.read_text())
    return loaded


def test_a_task_naming_an_unknown_model_is_rejected() -> None:
    raw = raw_config()
    raw["tasks"] = {"answer": ["groq-huge"]}

    with pytest.raises(ValidationError, match="unknown model: groq-huge"):
        ModelsConfig.model_validate(raw)


def test_a_misspelt_key_is_rejected() -> None:
    raw = raw_config()
    raw["retries"] = {"max_attempts": 2}

    with pytest.raises(ValidationError, match="retries"):
        ModelsConfig.model_validate(raw)


def test_a_provider_key_must_name_a_key_setting() -> None:
    raw = raw_config()
    raw["providers"]["groq"]["api_key"] = "DATABASE_URL"  # type: ignore[index]

    with pytest.raises(ValueError, match="not an API key setting"):
        build_router(ModelsConfig.model_validate(raw), settings())

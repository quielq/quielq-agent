"""Provider, price and policy settings, and where the platform keeps its files."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import load_dotenv

from quielq_agent.config import PROJECT_ROOT
from quielq_agent.cost_ledger import CostLedger

CONFIGS_DIR = PROJECT_ROOT / "configs"
AGENTS_DIR = PROJECT_ROOT / "fleet" / "agents"
MODEL_PROVIDERS = ("anthropic", "openrouter")


class SettingsError(ValueError):
    """The configs contradict each other, so the platform must not start."""


@dataclass(frozen=True)
class ModelRef:
    """A model and who serves it, written ``provider:model``."""

    provider: str
    model: str

    @classmethod
    def parse(cls, text: str) -> ModelRef:
        provider, _, model = text.partition(":")
        if provider not in MODEL_PROVIDERS or not model:
            raise SettingsError(f"{text!r} must look like anthropic:<model> or openrouter:<model>")
        return cls(provider, model)

    def __str__(self) -> str:
        return f"{self.provider}:{self.model}"


@dataclass
class Settings:
    providers: dict
    policy: dict
    data_dir: Path

    @property
    def models(self) -> dict[str, str]:
        return self.providers["models"]

    @property
    def default_model(self) -> str:
        return self.providers["default_model"]

    @property
    def max_steps(self) -> int:
        return int(self.providers.get("max_steps", 60))

    def ledger(self) -> CostLedger:
        return CostLedger.from_providers_config(self.providers, self.data_dir / "cost_ledger.jsonl")

    def has_key(self, provider: str) -> bool:
        env_key = self.providers["providers"][provider].get("env_key")
        return not env_key or bool(os.environ.get(env_key))

    def check(self) -> None:
        """Every listed model needs a price, or the daily cap would count it as free."""
        for text in [self.default_model, *self.models]:
            ref = ModelRef.parse(text)
            if ref.model not in self.providers["prices"][ref.provider]["by_model"]:
                raise SettingsError(f"no price for {text} in configs/providers.yaml")
        if self.default_model not in self.models:
            raise SettingsError(f"default_model {self.default_model} is not in the models list")


def load_settings(data_dir: Path | None = None) -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    data = Path(data_dir or os.environ.get("QA_DATA_DIR") or PROJECT_ROOT / "data").resolve()
    for folder in (data, data / "workspace", data / "documents", data / "conversations"):
        folder.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        providers=yaml.safe_load((CONFIGS_DIR / "providers.yaml").read_text()),
        policy=yaml.safe_load((CONFIGS_DIR / "tool_policy.yaml").read_text()),
        data_dir=data,
    )
    settings.check()
    return settings

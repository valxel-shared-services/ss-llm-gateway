"""Gateway policy: which providers and models a product may use, how outbound text is treated,
who may call, and what models cost. One YAML file per deployment (a ConfigMap), so each product
runs the gateway with its own data class and budgets."""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

DataClass = Literal["general", "payments", "phi"]
RedactionMode = Literal["off", "redact", "block"]
Operation = Literal["messages", "embeddings", "rerank", "responses"]

# What each provider type can do unless the policy narrows it. Rerank is opt-in: only some
# OpenAI-compatible servers (vLLM, TEI, Cohere, Voyage) serve it.
DEFAULT_OPERATIONS: dict[str, list[Operation]] = {
    "anthropic": ["messages"],
    "vertex": ["messages"],
    "foundry": ["messages"],
    "openai": ["messages", "embeddings", "responses"],
}


class Provider(BaseModel):
    type: Literal["anthropic", "openai", "vertex", "foundry"]
    base_url: str = ""  # vertex: https://<region>-aiplatform.googleapis.com unless set
    # foundry (Claude in Microsoft Foundry, providers/foundry.py): https://<resource>.services.ai.azure.com/anthropic
    api_key_env: str = ""  # empty for a self-hosted model that takes no key
    baa: bool = False  # a business associate agreement (or DPA) covers this provider
    self_hosted: bool = False  # runs inside the product's own network: data never leaves it
    models: list[str] = Field(default_factory=lambda: ["*"])
    operations: list[Operation] | None = None  # defaults by type (DEFAULT_OPERATIONS)
    embeddings_path: str = "/v1/embeddings"
    rerank_path: str = "/v1/rerank"
    # vertex (Claude on Vertex AI, providers/vertex.py): the project and region (or "global") it runs
    # in, and the Vertex AI name of each model callers name, where it carries a version. foundry:
    # model_versions maps the names callers use to the Foundry deployments' names.
    project: str = ""
    region: str = ""
    model_versions: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _anthropic_only_messages(self) -> Provider:
        if self.type in ("anthropic", "vertex", "foundry") and set(self.operations or []) - {"messages"}:
            raise ValueError(
                f"a {self.type} provider serves messages only; embeddings and rerank need another"
            )
        if self.type == "vertex":
            if not (self.project and self.region):
                raise ValueError("a vertex provider needs its project and region")
            if self.api_key_env:
                raise ValueError("a vertex provider takes no key: it uses the pod's own Google credentials")
            if not self.base_url:
                host = "aiplatform.googleapis.com"
                self.base_url = (
                    f"https://{host}" if self.region == "global" else f"https://{self.region}-{host}"
                )
        elif self.type == "foundry":
            if self.api_key_env:
                raise ValueError("a foundry provider takes no key: it uses the pod's own Entra ID identity")
            parts = self.base_url.rstrip("/").removeprefix("https://").split("/", 1)
            if not (
                self.base_url.startswith("https://")
                and parts[0].endswith(".services.ai.azure.com")
                and parts[1:] == ["anthropic"]
            ):
                raise ValueError(
                    "a foundry provider's base_url is https://<resource>.services.ai.azure.com/anthropic"
                )
            self.base_url = self.base_url.rstrip("/")
        elif not self.base_url:
            raise ValueError(f"a {self.type} provider needs its base_url")
        return self

    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "") if self.api_key_env else ""

    def missing_key(self) -> bool:
        return bool(self.api_key_env) and not self.api_key()

    def does(self, operation: Operation) -> bool:
        ops = self.operations if self.operations is not None else DEFAULT_OPERATIONS[self.type]
        return operation in ops

    def serves(self, model: str) -> bool:
        return any(fnmatch.fnmatch(model, p) for p in self.models)


class DataClassRule(BaseModel):
    require_baa: bool = False
    redaction: RedactionMode = "redact"
    detectors: list[str] = Field(
        default_factory=lambda: ["secret", "card_number", "us_ssn", "email", "phone"]
    )


class SessionGrant(BaseModel):
    """What a caller may hand out as session tokens (sessions.py): the most any one may spend and
    how long it may live, and how many may be open at once."""

    max_budget_usd: float = 20.0
    max_ttl_s: int = 7200
    max_open: int = 50


class Caller(BaseModel):
    key_sha256: str
    budget_usd_per_day: float = 25.0
    models: list[str] = Field(default_factory=lambda: ["*"])
    max_tokens: int = 8192
    max_inputs: int = 256  # texts per embeddings call, documents per rerank call
    sessions: SessionGrant | None = None  # may mint session tokens (POST /v1/sessions)
    # Data classes this caller may declare per request (`x-valxel-data-class`) and mint sessions
    # for, beyond the deployment's own: for an orchestrator, like the SDLC tool, working for
    # products of several classes through one gateway. The declared class's rule applies.
    data_classes: list[DataClass] = Field(default_factory=list)

    def may_use(self, model: str) -> bool:
        return any(fnmatch.fnmatch(model, p) for p in self.models)


class Price(BaseModel):
    """US dollars per million tokens."""

    input: float
    output: float = 0.0  # embeddings and rerank models have no output tokens
    per_request: float = 0.0  # a flat price per call, e.g. a rerank search
    cache_write: float | None = None  # defaults to 1.25 x input (5-minute cache writes)
    cache_read: float | None = None  # defaults to 0.1 x input


class Policy(BaseModel):
    product: str
    data_class: DataClass
    providers: dict[str, Provider]
    data_classes: dict[str, DataClassRule] = Field(default_factory=dict)
    callers: dict[str, Caller]
    pricing: dict[str, Price] = Field(default_factory=dict)  # model glob -> price
    # What a call sent through the Message Batches API costs, as a share of the price above.
    batch_price_factor: float = Field(default=0.5, gt=0, le=1)
    max_batch_requests: int = Field(default=10_000, gt=0)

    @field_validator("callers")
    @classmethod
    def _hex_keys(cls, v: dict[str, Caller]) -> dict[str, Caller]:
        for name, c in v.items():
            if len(c.key_sha256) != 64:
                raise ValueError(f"caller {name}: key_sha256 must be a hex SHA-256 of its key")
        return v

    @model_validator(mode="after")
    def _declared_classes_have_rules(self) -> Policy:
        for name, c in self.callers.items():
            missing = [d for d in c.data_classes if d not in self.data_classes]
            if missing:
                raise ValueError(
                    f"caller {name} may declare {', '.join(missing)} with no rule for it in data_classes"
                )
        return self

    @model_validator(mode="after")
    def _allowed_models_are_priced(self) -> Policy:
        """A caller's model glob that no price could ever cover is a mistake: gpt-* with only
        claude-* priced. Caught at load. Globs that are partly priced (claude-* beside
        claude-sonnet-*) load, and the gateway refuses each unpriced model when it is asked for:
        that refusal, for every caller, is what keeps an unpriced model out of the budget."""

        def literal(glob: str) -> str:
            return re.split(r"[*?\[]", glob, maxsplit=1)[0]

        def overlaps(a: str, b: str) -> bool:
            la, lb = literal(a), literal(b)
            return la.startswith(lb) or lb.startswith(la)

        for name, c in self.callers.items():
            unpriced = [m for m in c.models if not any(overlaps(m, p) for p in self.pricing)]
            if unpriced:
                raise ValueError(
                    f"caller {name} may use {', '.join(unpriced)} with no price in pricing: "
                    "price each (0 for a free model), or narrow the caller's models to priced ones"
                )
        return self

    def serves_data_class(self, data_class: str, caller: Caller | None = None) -> bool:
        """A session of this data class may use this gateway: its own class, general data, which
        every gateway's rules cover, or one its caller may declare. PHI never goes through a
        gateway set up for less unless the policy says so, rule and all."""
        return data_class in (self.data_class, "general") or (
            caller is not None and data_class in caller.data_classes
        )

    def class_for(self, declared: str, caller: Caller) -> str | None:
        """The data class a request is held to: the deployment's own, or one its caller declared and
        may declare. None if it declared one it may not."""
        if not declared or declared == self.data_class:
            return self.data_class
        return declared if declared in caller.data_classes else None

    def rule(self, data_class: str = "") -> DataClassRule:
        return self.data_classes.get(data_class or self.data_class, DataClassRule())

    def caller_for(self, key: str) -> tuple[str, Caller] | None:
        digest = hashlib.sha256(key.encode()).hexdigest()
        for name, c in self.callers.items():
            if c.key_sha256 == digest:
                return name, c
        return None

    def provider_for(
        self, model: str, operation: Operation = "messages", data_class: str = ""
    ) -> tuple[str, Provider] | None:
        """The first provider that serves the model for this operation and is allowed for this data
        class. Where a BAA is required, a self-hosted model qualifies too: the data stays inside."""
        rule = self.rule(data_class)
        for name, p in self.providers.items():
            allowed = p.baa or p.self_hosted or not rule.require_baa
            if p.serves(model) and p.does(operation) and allowed:
                return name, p
        return None

    def price(self, model: str) -> Price | None:
        for pattern, price in self.pricing.items():
            if fnmatch.fnmatch(model, pattern):
                return price
        return None


def load_policy(path: str | Path) -> Policy:
    return Policy.model_validate(yaml.safe_load(Path(path).read_text()))

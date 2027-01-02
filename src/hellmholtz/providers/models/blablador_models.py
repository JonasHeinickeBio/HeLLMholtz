"""Blablador model list - auto-generated from API.

This file contains the list of known Blablador models.
Edit this file to add new models or update existing ones.
For automatic synchronization with the API, use: hellm models sync
"""

from dataclasses import dataclass
import re

# Default token limit for unknown models
DEFAULT_TOKEN_LIMIT = 32768

# Endpoint each non-chat kind is served from (see the Blablador API reference / model shims).
KIND_ENDPOINTS: dict[str, str] = {
    "systemone": "/v1/systemone",
    "embedding": "/v1/embeddings",
    "rerank": "/v1/rerank (or /v1/score)",
    "image": "/v1/images/generations and /v1/images/edits",
    "video": "/v1/videos/sync",
    "speech": "/v1/audio/speech",
    "transcription": "/v1/audio/transcriptions",
    "geometry": "/v1/chat/completions with photos and text commands (alias-visual-geometry)",
    "molecular": "/v1/responses with a JSON job request",
}
# Kinds that answer on /v1/chat/completions; only "chat" is benchmarked for quality.
CHAT_CAPABLE_KINDS = frozenset({"chat", "ocr", "anonymizer", "specialist"})


# (kind, identifier prefixes, identifier substrings) checked in order against the
# identifier only (never the description, which may say "images" for a chat model).
_KIND_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("systemone", ("clef", "laya"), ()),
    ("embedding", ("gpt-3.5", "text-davinci"), ("embed",)),
    ("rerank", (), ("rerank",)),
    ("image", ("flux", "qwen-image", "image"), ()),
    ("video", ("video", "minimax-h"), ()),
    ("speech", ("voice", "fish", "drama"), ()),
    ("transcription", (), ("whisper",)),
    ("geometry", ("visual-geometry", "vggt"), ()),
    ("molecular", ("esmfold", "bioemu", "rfdiffusion", "bindcraft", "proteina"), ()),
    ("ocr", ("ocr",), ("lightonocr",)),
    ("anonymizer", ("anonymizer",), ()),
    # Needs its own prompt format (one user message with a fixed structure): not a general chat model.
    ("specialist", ("cellgemma",), ()),
)


def infer_model_kind(name: str) -> str:
    """Endpoint family of a model, judged from its identifier (not its description)."""
    ident = re.sub(r"^\d+\s*-\s*", "", name.strip().lower()).removeprefix("alias-")
    ident = ident.split(" - ")[0]
    for kind, prefixes, parts in _KIND_RULES:
        if ident.startswith(prefixes) if prefixes else False:
            return kind
        if any(part in ident for part in parts):
            return kind
    return "chat"


@dataclass
class BaseModel:
    """Base model class with shared attributes for Blablador models.

    Attributes:
        name: Display name of the model
        alias: Short alias for the model (optional)
        description: Detailed description of model capabilities
        source: Provider source (default: 'Blablador')
    """

    name: str
    alias: str | None = None
    description: str = ""
    source: str = ""


@dataclass
class BlabladorModel(BaseModel):
    """Model configuration for Blablador models.

    Attributes:
        id: Model ID from the API
        original_api_id: Original API ID (if different from formatted ID)
        description_separator: Separator used in API ID formatting
        max_context_tokens: Maximum context window size in tokens
        available: Whether the model is available (online check succeeded)
        model_kind: API surface of the model: 'chat' (OpenAI-compatible chat
            completions), 'ocr' / 'anonymizer' / 'specialist' (chat-style utilities that are not quality-benchmarked), or a
            non-chat kind from KIND_ENDPOINTS such as 'systemone', 'embedding',
            'image' or 'molecular'. Left at 'chat' it is inferred from the name.
    """

    id: str = ""
    original_api_id: str | None = None
    description_separator: str = " - "  # Separator between name and description in API ID
    max_context_tokens: int = DEFAULT_TOKEN_LIMIT  # Default context window size
    available: bool = True  # Whether the model is available (online check succeeded)
    model_kind: str = "chat"  # inferred from the name when left at "chat"; see infer_model_kind

    def __post_init__(self) -> None:
        if self.model_kind == "chat":
            self.model_kind = infer_model_kind(self.name)

    @property
    def is_chat_capable(self) -> bool:
        """True if the model answers on /v1/chat/completions."""
        return self.model_kind in CHAT_CAPABLE_KINDS

    @property
    def endpoint(self) -> str:
        return KIND_ENDPOINTS.get(self.model_kind, "/v1/chat/completions")

    @property
    def display_string(self) -> str:
        """Generate a human-readable display string for the model.

        Combines ID, name, alias, and description into a formatted string
        suitable for user-facing display.

        Returns:
            Formatted string like '1 - GPT-OSS-120b (alias) - description'
        """
        parts = [self.id, self.name]
        if self.alias:
            parts.append(f"({self.alias})")
        if self.description:
            parts.append(f"- {self.description}")
        return " - ".join(parts)

    @property
    def api_id(self) -> str:
        """Reconstructs the ID string expected by the API.

        Uses description_separator field to handle API formatting variations.
        Default separator is " - ", but some models (e.g., Qwen3 235) use ", ".

        For models with full formatted IDs (from API), returns ID as-is.
        For models with short IDs, formats as "ID - Name - Description"
        For models without numeric IDs (aliases, new models), uses just the name.
        """
        # Prefer the exact API identifier when available (e.g., from /models response).
        if self.original_api_id:
            return self.original_api_id

        # If ID contains spaces or commas, it's already a full formatted ID from API
        if " " in self.id or "," in self.id:
            return self.id
        # Otherwise, format it
        if self.id:  # Has short ID
            if self.description:
                return f"{self.id} - {self.name}{self.description_separator}{self.description}"
            return f"{self.id} - {self.name}"
        else:  # No numeric ID, use name directly
            return self.name


# Models known to have specific IDs and descriptions
KNOWN_MODELS: list[BlabladorModel] = [
    # Models currently returned by the Blablador API
    BlabladorModel(
        id="15",
        name="Apertus-8B-Instruct-2509",
        description="A new swiss model from September 2025",
        source="Blablador",
        max_context_tokens=32768,  # 32k context window typical for 8B models
        available=False,
    ),
    BlabladorModel(
        id="20",
        name="EVE-Instruct",
        description="Expert Earth Observation and Earth Science domains",
        source="Blablador",
        max_context_tokens=131072,
        available=False,
    ),
    BlabladorModel(
        id="01",
        name="GPT-OSS-120b",
        description="Open model released by OpenAI in August 2025",
        source="Blablador",
        max_context_tokens=131072,
    ),
    BlabladorModel(
        id="01",
        name="MiniMax-M2.7",
        description="MiniMax best model as of April, 2026",
        source="Blablador",
        max_context_tokens=131072,
        available=False,
    ),
    BlabladorModel(
        id="02",
        name="Qwen3.5-122B-A10B-FP8",
        description="General-purpose large multimodal model",
        source="Blablador",
        max_context_tokens=131072,
        available=False,
    ),
    BlabladorModel(
        id="09",
        name="Qwen3-Coder-Next-FP8",
        description="Code model from Feb 2026",
        source="Blablador",
        max_context_tokens=262144,  # 256k native, extensible up to 1M
        available=False,
    ),
    BlabladorModel(
        id="07",
        name="Qwen3.5-35B-A3B",
        description="Multimodal model from Feb 2026",
        source="Blablador",
        max_context_tokens=262144,  # 256k native, extensible up to 1M
        available=False,
    ),
    BlabladorModel(
        id="999 - Mis",
        name="Mis",
        description="Internal miscellaneous model",
        source="Blablador",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="eve-instruct-4gpu",
        description="EVE instruct deployment on 4 GPUs",
        source="Blablador",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="faster-whisper-large-v3",
        description="Whisper large-v3 speech model",
        source="Blablador",
        max_context_tokens=32768,
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="nemotron-3-nano-omni-30b-bf16-262k-8gpu",
        description="Nemotron omni 30B model",
        source="Blablador",
        max_context_tokens=262144,
        available=False,
    ),
    BlabladorModel(
        id="08",
        name="Qwen3.6-35B-A3B-FP8",
        description="Multimodal model from Apr 2026",
        source="Blablador",
        max_context_tokens=131072,
        available=False,
    ),
    # Alias models for optimized routing
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="alias-fast",
        alias="fast",
        description="Optimized for speed - fastest available model",
        source="Blablador",
        max_context_tokens=131072,  # Typically uses smaller models with 32k
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="alias-large",
        alias="large",
        description="Optimized for capability - most capable available model",
        source="Blablador",
        max_context_tokens=262144,  # Large models typically have 128k
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="alias-huge",
        alias="huge",
        description="Optimized for maximum capability - largest available model",
        source="Blablador",
        max_context_tokens=1048576,  # Huge models typically have 128k+
    ),
    BlabladorModel(
        id="",
        name="alias-code",
        alias="code",
        description="Optimized for coding tasks (128k context, 32768 output)",
        source="Blablador",
        max_context_tokens=262144,
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="alias-apertus",
        alias="apertus",
        description="Alias for Apertus models",
        source="Blablador",
        max_context_tokens=262144,  # 32k for Apertus
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="alias-eve",
        alias="eve",
        description="Alias for EVE-Instruct models",
        source="Blablador",
        max_context_tokens=131072,
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="alias-qwen3-8b-embeddings",
        alias="qwen3-8b-embeddings",
        description="Optimized for Qwen3 8B embeddings",
        source="Blablador",
        max_context_tokens=8192,
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="alias-qwen35-35b-a3b",
        alias="qwen35-35b-a3b",
        description="Alias for Qwen3.5-35B-A3B",
        source="Blablador",
        max_context_tokens=131072,
        available=False,
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="alias-qwen36-35b",
        alias="qwen36-35b",
        description="Alias for Qwen3.6-35B-A3B-FP8",
        source="Blablador",
        max_context_tokens=131072,
        available=False,
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="alias-embeddings",
        alias="embeddings",
        description="Optimized for text embeddings",
        source="Blablador",
        max_context_tokens=8192,  # 8k typical for embeddings
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="alias-function-call",
        alias="function-call",
        description="Optimized for function calling tasks",
        source="Blablador",
        max_context_tokens=131072,  # 128k context for function calling
        available=False,
    ),
    # System-One typed-decision models (Jev-compatible /v1/systemone API, no chat surface)
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="alias-laya",
        alias="laya",
        description="System-One decision model (Jev-compatible) served via /v1/systemone",
        source="Blablador",
        max_context_tokens=8192,  # Laya context, updated limit
        available=False,
        model_kind="systemone",
    ),
    # Legacy OpenAI-compatible models
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="gpt-3.5-turbo",
        description="Legacy GPT-3.5 Turbo model",
        source="Blablador",
        max_context_tokens=8192,  # 16k context for GPT-3.5-turbo
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="text-davinci-003",
        description="Legacy text generation model",
        source="Blablador",
        max_context_tokens=8192,  # 4k context for legacy models
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="text-embedding-ada-002",
        description="Legacy text embedding model",
        source="Blablador",
        max_context_tokens=8192,  # 8k typical for embeddings
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="Ministral-3-14B-Instruct-2512",
        description="Ministral 3 14B Instruct model from September 2025",
        source="Blablador",
        max_context_tokens=131072,  # 128k context for ministral
        available=False,
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="Qwen3 235",
        description="Qwen3 235B model",
        source="Blablador",
        max_context_tokens=131072,  # 128k context for Qwen3
        available=False,
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="Phi-4-multimodal-instruct",
        description="Phi-4 multimodal instruct model",
        source="Blablador",
        max_context_tokens=16384,  # 16k context for Phi
        available=False,
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="MiniMax-M2.1",
        description="MiniMax M2.1 model",
        source="Blablador",
        max_context_tokens=131072,  # 128k context for MiniMax
        available=False,
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="Qwen3-Coder-30B-A3B-Instruct",
        description="Qwen3 Coder 30B A3B Instruct model",
        source="Blablador",
        max_context_tokens=131072,  # 128k context for Qwen3 Coder
        available=False,
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="Devstral-Small-2-24B-Instruct-2512",
        description="Devstral Small 2 24B Instruct model from September 2025",
        source="Blablador",
        max_context_tokens=131072,  # 128k context for Devstral
        available=False,
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="Qwen3-Next",
        description="Qwen3 Next generation model",
        source="Blablador",
        max_context_tokens=131072,  # 128k context for Qwen3 Next
        available=False,
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="Qwen3-VL-32B-Instruct-FP8",
        description="Qwen3 VL 32B Instruct FP8 multimodal model",
        source="Blablador",
        max_context_tokens=131072,  # 128k context for Qwen3 VL
        available=False,
    ),
    BlabladorModel(
        id="",  # No numeric ID, uses name directly
        name="Tongyi-DeepResearch-30B-A3B",
        description="Tongyi DeepResearch 30B A3B model",
        source="Blablador",
        max_context_tokens=131072,  # 128k context for DeepResearch
        available=False,
    ),
    BlabladorModel(
        id="02 - Qwen3.5-122B-A10B-FP8, general purpose large model",
        name="Qwen3.5-122B-A10B-FP8, general purpose large model",
        description="Model from Blablador API",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="09 - Qwen3-Coder-Next-FP8 from Feb 2026",
        name="Qwen3-Coder-Next-FP8 from Feb 2026",
        description="Model from Blablador API",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="10 - Muse Glimmer 30b - the newest META model as of August 11, 2026",
        name="Muse Glimmer 30b",
        description="Model from Blablador API",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="10 - Qwen3.5-397B-A17B",
        name="Qwen3.5-397B-A17B",
        description="Model from Blablador API",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="90 - MiniMax-M3-AWQ-INT4 (strube1-booster)",
        name="MiniMax-M3-AWQ-INT4 (strube1-booster)",
        description="Model from Blablador API",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="99 - GLM-5.2-AWQ-INT4",
        name="GLM-5.2-AWQ-INT4",
        description="Model from Blablador API",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="DeepSeek-V4-Flash-0731",
        description="Model from Blablador API",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="alias-deepseek-v4-flash-0731",
        description="Model from Blablador API",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="alias-glm-huge",
        description="Model from Blablador API",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="alias-minimax-m3-awq-int4",
        description="Model from Blablador API",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="alias-muse",
        description="Model from Blablador API",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="alias-qwen-huge",
        description="Model from Blablador API",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="Kimi-K3-1M",
        description="Model from Blablador API",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="alias-kimi-k3-1m",
        description="Model from Blablador API",
        max_context_tokens=1048576,
    ),
    BlabladorModel(
        id="02 - Qwen3.8-Flash-Next-NVFP4, general purpose large model",
        name="Qwen3.8-Flash-Next-NVFP4, general purpose large model",
        description="Model from Blablador API",
        max_context_tokens=262144,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="alias-qwen3.8-flash-next",
        description="Model from Blablador API",
        max_context_tokens=262144,
    ),
    BlabladorModel(
        id="07 - Qwen3.8-27B-FP8 - Multimodal model from Aug 2026",
        name="Qwen3.8-27B-FP8",
        description="Model from Blablador API",
        max_context_tokens=262144,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="alias-qwen38-27b",
        description="Model from Blablador API",
        max_context_tokens=262144,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="alias-default",
        description="Model from Blablador API",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="00 - Aleph Kolibri",
        name="Aleph Kolibri",
        description="Model from Blablador API",
        max_context_tokens=262144,
        available=False,
    ),
    BlabladorModel(
        id="10 - A good european model - Mistral 4 Large",
        name="A good european model",
        description="Model from Blablador API",
        max_context_tokens=262144,
        available=False,
    ),
    BlabladorModel(
        id="15 - DeepSeek-V4.1-Flash on JUWELS Booster",
        name="DeepSeek-V4.1-Flash on JUWELS Booster",
        description="Model from Blablador API",
        max_context_tokens=1048576,
        available=False,
    ),
    BlabladorModel(
        id="20 - MedGemma - A model for medical text and image comprehension to accelerate building healthcare-based AI applications",
        name="MedGemma",
        description="Model from Blablador API",
        max_context_tokens=131072,
        available=False,
    ),
    BlabladorModel(
        id="30 - Swiss AI: Apertus-v1.5-70B",
        name="Swiss AI: Apertus-v1.5-70B",
        description="Model from Blablador API",
        max_context_tokens=262144,
        available=False,
    ),
    BlabladorModel(
        id="80 - MiMo-V2.6-Flash-RL on Juwels Booster",
        name="MiMo-V2.6-Flash-RL on Juwels Booster",
        description="Model from Blablador API",
        max_context_tokens=1048576,
        available=False,
    ),
    BlabladorModel(
        id="80 - MiMo-V2.6-Pro-RL on Juwels Booster",
        name="MiMo-V2.6-Pro-RL on Juwels Booster",
        description="Model from Blablador API",
        max_context_tokens=1048576,
        available=False,
    ),
    BlabladorModel(
        id="90 - Glm-5.3-Flash on Juwels Booster",
        name="Glm-5.3-Flash on Juwels Booster",
        description="Model from Blablador API",
        max_context_tokens=1048576,
        available=False,
    ),
    BlabladorModel(
        id="90 - Kimi-K3 1M on Juwels Booster",
        name="Kimi-K3 1M on Juwels Booster",
        description="Model from Blablador API",
        max_context_tokens=1048576,
        available=False,
    ),
    BlabladorModel(
        id="90 - Qwen 3.8-27B on Juwels Booster",
        name="Qwen 3.8-27B on Juwels Booster",
        description="Model from Blablador API",
        max_context_tokens=262144,
        available=False,
    ),
    BlabladorModel(
        id="90 - Qwen 3.8-Flash-Next-125B-AWQ-W4A16 on Juwels Booster - An excellent model from September 2026",
        name="Qwen 3.8-Flash-Next-125B-AWQ-W4A16 on Juwels Booster",
        description="Model from Blablador API",
        max_context_tokens=940000,
        available=False,
    ),
    BlabladorModel(
        id="999 - FLUX.2-dev - An image generator (Black Forest Labs)",
        name="FLUX.2-dev",
        description="Model from Blablador API",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="999 - Qwen-Image-2.1 on JUWELS Booster (generation + editing)",
        name="Qwen-Image-2.1 on JUWELS Booster (generation + editing)",
        description="Model from Blablador API",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="Anonymizer: M-size ShinrAI PII 1.3",
        name="Anonymizer: M-size ShinrAI PII 1.3",
        description="Model from Blablador API",
        max_context_tokens=32768,
    ),
    BlabladorModel(
        id="Muse-Spark-Open-816B-A42B - Built with Muse Spark Open",
        name="Built with Muse Spark Open",
        description="Model from Blablador API",
        max_context_tokens=1048576,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="Swift-Qwen3.8-27b",
        description="Model from Blablador API",
        max_context_tokens=262144,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="alias-aleph-kolibri-1",
        description="Model from Blablador API",
        max_context_tokens=262144,
    ),
    BlabladorModel(
        id="",
        name="alias-anonymizer",
        description="Model from Blablador API",
        max_context_tokens=32768,
    ),
    BlabladorModel(
        id="",
        name="alias-apertus-70b",
        description="Model from Blablador API",
        max_context_tokens=262144,
    ),
    BlabladorModel(
        id="",
        name="alias-clef",
        description="Model from Blablador API",
        max_context_tokens=16384,
    ),
    BlabladorModel(
        id="",
        name="alias-deepseek-v41-flash-booster",
        description="Model from Blablador API",
        max_context_tokens=1048576,
    ),
    BlabladorModel(
        id="",
        name="alias-flux2",
        description="Model from Blablador API",
        max_context_tokens=32768,
    ),
    BlabladorModel(
        id="",
        name="alias-glm-5.3-flash",
        description="Model from Blablador API",
        max_context_tokens=1048576,
    ),
    BlabladorModel(
        id="",
        name="alias-hyperqwen",
        description="Model from Blablador API",
        max_context_tokens=150000,
    ),
    BlabladorModel(
        id="",
        name="alias-hyperqwen-27b",
        description="Model from Blablador API",
        max_context_tokens=150000,
    ),
    BlabladorModel(
        id="",
        name="alias-image",
        description="Model from Blablador API",
        max_context_tokens=32768,
    ),
    BlabladorModel(
        id="",
        name="alias-medgemma",
        description="Model from Blablador API",
        max_context_tokens=131072,
    ),
    BlabladorModel(
        id="",
        name="alias-mimo-v2.6-flash",
        description="Model from Blablador API",
        max_context_tokens=524288,
    ),
    BlabladorModel(
        id="",
        name="alias-mimo-v2.6-pro",
        description="Model from Blablador API",
        max_context_tokens=1048576,
    ),
    BlabladorModel(
        id="",
        name="alias-mistral-large",
        description="Model from Blablador API",
        max_context_tokens=262144,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="alias-muse-spark",
        description="Model from Blablador API",
        max_context_tokens=1048576,
    ),
    BlabladorModel(
        id="",
        name="alias-ocr",
        description="Model from Blablador API",
        max_context_tokens=262144,
    ),
    BlabladorModel(
        id="",
        name="alias-qwen3-4b-embeddings",
        description="Model from Blablador API",
        max_context_tokens=32768,
    ),
    BlabladorModel(
        id="",
        name="alias-qwen3-4b-reranker",
        description="Model from Blablador API",
        max_context_tokens=32768,
    ),
    BlabladorModel(
        id="",
        name="alias-qwen3-4b-reranking",
        description="Model from Blablador API",
        max_context_tokens=32768,
    ),
    BlabladorModel(
        id="",
        name="alias-qwen3-8b-reranking",
        description="Model from Blablador API",
        max_context_tokens=131072,
    ),
    BlabladorModel(
        id="",
        name="alias-qwen3.8-27b",
        description="Model from Blablador API",
        max_context_tokens=262144,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="alias-qwen38-quick",
        description="Model from Blablador API",
        max_context_tokens=262144,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="alias-video",
        description="Model from Blablador API",
        max_context_tokens=32768,
    ),
    BlabladorModel(
        id="",
        name="alias-voice-drama3",
        description="Model from Blablador API",
        max_context_tokens=4096,
    ),
    BlabladorModel(
        id="",
        name="deepseek-v4.1-flash-at-hzdr",
        description="Model from Blablador API",
        max_context_tokens=32768,
    ),
    BlabladorModel(
        id="",
        name="trustllm-v2-8b-sft",
        description="Model from Blablador API",
        max_context_tokens=4096,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="trustllm-v2-8b-sft-8k",
        description="Model from Blablador API",
        max_context_tokens=8192,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="trustllm-v2-8b-sft-mixb2-exp",
        description="Model from Blablador API",
        max_context_tokens=8192,
        available=False,
    ),
    BlabladorModel(
        id="07 - Qwen4-35B - Multimodal model from Dec 2026",
        name="Qwen4-35B",
        description="Model from Blablador API",
        max_context_tokens=1048576,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="alias-qwen4-35b",
        description="Model from Blablador API",
        max_context_tokens=262144,
    ),
    BlabladorModel(
        id="Apertus 1.5 70B (Swiss AI) - fully open, many European languages, 256k context",
        name="fully open, many European languages, 256k context",
        description="Model from Blablador API",
        max_context_tokens=262144,
    ),
    BlabladorModel(
        id="Bienenelfe 1.1 (Aleph Alpha) - German-made model, 256k context",
        name="German-made model, 256k context",
        description="Model from Blablador API",
        max_context_tokens=262144,
    ),
    BlabladorModel(
        id="CellGemma E4B - single-cell perturbation response (Google DeepMind)",
        name="single-cell perturbation response (Google DeepMind)",
        description="Model from Blablador API",
        max_context_tokens=16384,
        model_kind="specialist",
    ),
    BlabladorModel(
        id="DeepSeek V4.1 Flash - fast reasoning & coding, 1M context",
        name="fast reasoning & coding, 1M context",
        description="Model from Blablador API",
        max_context_tokens=1048576,
    ),
    BlabladorModel(
        id="EVE - Earth observation & Earth science expert, 128k context",
        name="Earth observation & Earth science expert, 128k context",
        description="Model from Blablador API",
        max_context_tokens=131072,
    ),
    BlabladorModel(
        id="Ergo (Amazon) - coding & agentic tool use, 512k context",
        name="coding & agentic tool use, 512k context",
        description="Model from Blablador API",
        max_context_tokens=524288,
    ),
    BlabladorModel(
        id="GLM-5.3 Flash - very fast general chat & coding, 1M context",
        name="very fast general chat & coding, 1M context",
        description="Model from Blablador API",
        max_context_tokens=1048576,
    ),
    BlabladorModel(
        id="Hydrogen 1.0 - science: chemistry, materials, life sciences, 256k context",
        name="science: chemistry, materials, life sciences, 256k context",
        description="Model from Blablador API",
        max_context_tokens=262144,
    ),
    BlabladorModel(
        id="Kimi K3.1 Pro - strongest all-rounder: reasoning, code, images, 1M context",
        name="strongest all-rounder: reasoning, code, images, 1M context",
        description="Model from Blablador API",
        max_context_tokens=1048576,
    ),
    BlabladorModel(
        id="MedGemma 2 - medical text & image questions, 128k context",
        name="medical text & image questions, 128k context",
        description="Model from Blablador API",
        max_context_tokens=131072,
    ),
    BlabladorModel(
        id="MiMo V2.6 Flash - fastest reasoning model, 512k context",
        name="fastest reasoning model, 512k context",
        description="Model from Blablador API",
        max_context_tokens=524288,
    ),
    BlabladorModel(
        id="MiMo V2.6 Pro - deep reasoning & math, 1M context",
        name="deep reasoning & math, 1M context",
        description="Model from Blablador API",
        max_context_tokens=1048576,
    ),
    BlabladorModel(
        id="Mistral 4 Large - European model, multilingual, 256k context",
        name="European model, multilingual, 256k context",
        description="Model from Blablador API",
        max_context_tokens=262144,
        available=False,
    ),
    BlabladorModel(
        id="Muse Spark Open 816B - large general model, 1M context",
        name="large general model, 1M context",
        description="Model from Blablador API",
        max_context_tokens=1048576,
    ),
    BlabladorModel(
        id="Qwen 3.8 Flash Next 125B - strong general model, ~940k context",
        name="strong general model, ~940k context",
        description="Model from Blablador API",
        max_context_tokens=262144,
    ),
    BlabladorModel(
        id="Qwen 4 35B - very fast everyday chat, code & images, 256k context",
        name="very fast everyday chat, code & images, 256k context",
        description="Model from Blablador API",
        max_context_tokens=262144,
    ),
    BlabladorModel(
        id="Swift Qwen 3.8 27B - quick answers & code, 256k context",
        name="quick answers & code, 256k context",
        description="Model from Blablador API",
        max_context_tokens=262144,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="alias-arete",
        description="Model from Blablador API",
        max_context_tokens=150000,
    ),
    BlabladorModel(
        id="",
        name="alias-bienenelfe-1.1",
        description="Model from Blablador API",
        max_context_tokens=262144,
    ),
    BlabladorModel(
        id="",
        name="alias-bindcraft",
        description="Model from Blablador API",
        max_context_tokens=32768,
    ),
    BlabladorModel(
        id="",
        name="alias-bioemu2",
        description="Model from Blablador API",
        max_context_tokens=32768,
    ),
    BlabladorModel(
        id="",
        name="alias-cellgemma",
        description="Model from Blablador API",
        max_context_tokens=16384,
    ),
    BlabladorModel(
        id="",
        name="alias-ergo",
        description="Model from Blablador API",
        max_context_tokens=524288,
    ),
    BlabladorModel(
        id="",
        name="alias-esmfold2",
        description="Model from Blablador API",
        max_context_tokens=32768,
    ),
    BlabladorModel(
        id="",
        name="alias-hyper-arete",
        description="Model from Blablador API",
        max_context_tokens=150000,
    ),
    BlabladorModel(
        id="",
        name="alias-kimi-k31-pro",
        description="Model from Blablador API",
        max_context_tokens=1048576,
    ),
    BlabladorModel(
        id="",
        name="alias-proteina-complexa",
        description="Model from Blablador API",
        max_context_tokens=32768,
    ),
    BlabladorModel(
        id="",
        name="alias-rfdiffusion3",
        description="Model from Blablador API",
        max_context_tokens=32768,
    ),
    BlabladorModel(
        id="",
        name="alias-science",
        description="Model from Blablador API",
        max_context_tokens=262144,
    ),
    BlabladorModel(
        id="",
        name="alias-visual-geometry",
        description="Model from Blablador API",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="",
        name="vggt-omega-1b",
        description="Model from Blablador API",
        max_context_tokens=32768,
        available=False,
    ),
    BlabladorModel(
        id="GPT-OSS-120b - an open model released by OpenAI in August 2025",
        name="GPT-OSS-120b - an open model released by OpenAI in August 2025",
        description="Model from Blablador API",
        max_context_tokens=131072,
    ),
    BlabladorModel(
        id="DeepSeek V4.1 Flash 1214 - fast reasoning & coding - 1M context at HZDR",
        name="DeepSeek V4.1 Flash 1214 - fast reasoning & coding - 1M context at HZDR",
        description="Model from Blablador API",
        max_context_tokens=32768,
    ),
    BlabladorModel(
        id="Mistral 5 Flash - Newest European model, much better than Mistral 4, multilingual, 1M context",
        name="Mistral 5 Flash - Newest European model, much better than Mistral 4, multilingual, 1M context",
        description="Model from Blablador API",
        max_context_tokens=1048576,
    ),
    BlabladorModel(
        id="Mistral 5 Nano - Newest European model, much better than Mistral 4, multilingual, 1M context",
        name="Mistral 5 Nano - Newest European model, much better than Mistral 4, multilingual, 1M context",
        description="Model from Blablador API",
        max_context_tokens=1048576,
    ),
    BlabladorModel(
        id="Muse Glimmer 1.5 30B - fast agentic coding, tools & images, 256k context",
        name="Muse Glimmer 1.5 30B - fast agentic coding, tools & images, 256k context",
        description="Model from Blablador API",
        max_context_tokens=262144,
    ),
    BlabladorModel(
        id="",
        name="alias-glimmer",
        description="Model from Blablador API",
        max_context_tokens=262144,
    ),
    BlabladorModel(
        id="",
        name="alias-mistral5-flash",
        description="Model from Blablador API",
        max_context_tokens=1048576,
    ),
    BlabladorModel(
        id="",
        name="alias-mistral5-nano",
        description="Model from Blablador API",
        max_context_tokens=1048576,
    ),
    BlabladorModel(
        id="",
        name="alias-qwen3.8-flash-next-940k",
        description="Model from Blablador API",
        max_context_tokens=940000,
    ),
    BlabladorModel(
        id="90 - Qwen 4-35B-A3B on Juwels Booster",
        name="Qwen 4-35B-A3B on Juwels Booster",
        description="Model from Blablador API",
        max_context_tokens=262144,
    ),
    BlabladorModel(
        id="FLUX.2 - image generator (Black Forest Labs)",
        name="FLUX.2 - image generator (Black Forest Labs)",
        description="Model from Blablador API",
        max_context_tokens=32768,
    ),
    BlabladorModel(
        id="Qwen-Image 2.1 - image generation & editing",
        name="Qwen-Image 2.1 - image generation & editing",
        description="Model from Blablador API",
        max_context_tokens=32768,
    ),
]

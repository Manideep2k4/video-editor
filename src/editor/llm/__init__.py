## WHY: Give callers one import point for LLM client and config
## WHAT: Exports ChatClient, ConfigError, LLMError, OpenAICompatClient, PRESETS and client_from_env
## RAISES: re-export errors follow the imported modules
## CHANGE HERE: Add a name here when it becomes part of the public LLM API
from .client import ChatClient, LLMError, OpenAICompatClient
from .providers import PRESETS, ConfigError, client_from_env

__all__ = [
    "ChatClient",
    "ConfigError",
    "LLMError",
    "OpenAICompatClient",
    "PRESETS",
    "client_from_env",
]

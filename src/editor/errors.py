## WHY: Give ASR failures one typed, user-facing error that CLIs can map to exit 2
## WHAT: Defines AsrError (a RuntimeError subclass so existing callers still catch it)
## RAISES: nothing here; raised by ASR transcribers
## CHANGE HERE: Shared typed error hierarchy only
"""Typed errors shared across subsystems without import cycles."""


class AsrError(RuntimeError):
    """User-facing ASR failure (missing key, rate limit, worker failure).

    Subclasses RuntimeError so existing `except RuntimeError` callers and tests keep
    working; CLIs map it via `friendly_error_message` to one-line `error:` stderr, exit 2.
    """

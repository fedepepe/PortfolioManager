"""Logging of the entry points (main.py, tasks.py), without secrets: the Degiro login tokens and account numbers, the
Telegram bot token, the IBKR Flex token.
"""

import logging
import os
import re
from logging.handlers import RotatingFileHandler

# Degiro session ids (login tokens) and account numbers, as they appear in the messages of degiro-connector, the
# Telegram bot token and the IBKR Flex token
SECRET_PATTERNS = [
    (re.compile(r"""(['"]?sessionId['"]?\s*[:=]\s*['"]?)[^'",;&\s}]+"""), r'\1<hidden>'),
    (re.compile(r'(jsessionid=)[^;&?/\s"\']+', re.IGNORECASE), r'\1<hidden>'),
    (re.compile(r"""(['"]?intAccount['"]?\s*[:=]\s*['"]?)\d+"""), r'\1<hidden>'),
    (re.compile(r'(/account/info/)\d+'), r'\1<hidden>'),
    # Telegram bot tokens (bot id:secret), e.g. in the URLs of the Bot API
    (re.compile(r'\d{5,}:[A-Za-z0-9_-]{30,}'), '<hidden>'),
    # the Interactive Brokers Flex Web Service token, the t parameter of its URLs
    (re.compile(r'([?&]t=)[^&\s\'"]+'), r'\1<hidden>'),
]


def hide_secrets(text: str) -> str:
    """The text with the secrets (SECRET_PATTERNS) replaced by <hidden>."""
    for pattern, replacement in SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class HideSecrets(logging.Filter):
    """Removes the secrets (SECRET_PATTERNS) from the messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Rewrite the message and the traceback of the record (always kept)."""
        message = record.getMessage()
        hidden = hide_secrets(message)
        if hidden != message:
            record.msg, record.args = hidden, None
        # the traceback is formatted from exc_info unless exc_text is already set
        if record.exc_info and not record.exc_text:
            record.exc_text = hide_secrets(logging.Formatter().formatException(record.exc_info))
        return True


def configure_logging(level: int = logging.INFO):
    """Log to the console; degiro-connector only from warnings (its login messages contain the session id), yfinance
    only critical errors, and every message without secrets (see hide_secrets).
    """
    logging.basicConfig(level=level, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    logging.getLogger('degiro_connector').setLevel(max(level, logging.WARNING))
    # yfinance logs an error for every listing without data (e.g. the candidates of a search): our code reports failures
    logging.getLogger('yfinance').setLevel(logging.CRITICAL)
    for handler in logging.getLogger().handlers:
        handler.addFilter(HideSecrets())


LOG_FILE_SIZE = 1_000_000  # bytes of a log file before it is renamed .1 (the older ones .2, .3)
LOG_FILE_COPIES = 3


def add_log_file(path: str):
    """Write the messages to a file too (for a process without console), without secrets; the file is renewed when
    it reaches LOG_FILE_SIZE, the last LOG_FILE_COPIES kept.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    handler = RotatingFileHandler(path, maxBytes=LOG_FILE_SIZE, backupCount=LOG_FILE_COPIES, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s'))
    handler.addFilter(HideSecrets())
    logging.getLogger().addHandler(handler)

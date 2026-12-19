"""Messages to the user's phone through a Telegram bot (Bot API: one HTTPS request per message).

The bot and the chat are in the credentials folder, file TELEGRAM_FILE: {"bot_token": "...", "chat_id": "..."}. The
token is a secret (it controls the bot): hide_secrets removes it from logs and messages.
"""

import json
import os

import requests

from portfolio_manager.config.settings import CREDENTIALS_DIR
from portfolio_manager.utils.logs import hide_secrets

TELEGRAM_FILE = 'telegram.json'
TELEGRAM_API = 'https://api.telegram.org'
SEND_TIMEOUT = 15  # seconds


class TelegramError(Exception):
    """A message could not be sent (no bot configured, network, or refused by Telegram); without the token."""


def telegram_configured(folder: str = CREDENTIALS_DIR) -> bool:
    """Whether the settings file of the bot exists (not read)."""
    return os.path.isfile(os.path.join(folder, TELEGRAM_FILE))


def telegram_settings(folder: str = CREDENTIALS_DIR) -> tuple[str, str]:
    """The bot token and the chat id."""
    path = os.path.join(folder, TELEGRAM_FILE)
    if not os.path.isfile(path):
        raise TelegramError(f'No Telegram bot configured: {TELEGRAM_FILE} is missing in the credentials folder')
    with open(path, encoding='utf-8') as f:
        settings = json.load(f)
    if not settings.get('bot_token') or not settings.get('chat_id'):
        raise TelegramError(f'{TELEGRAM_FILE} needs a bot_token and a chat_id')
    return str(settings['bot_token']), str(settings['chat_id'])


def send_message(text: str, folder: str = CREDENTIALS_DIR):
    """Send a text message to the chat of the bot (TelegramError if it fails)."""
    token, chat_id = telegram_settings(folder)
    try:
        response = requests.post(
            f'{TELEGRAM_API}/bot{token}/sendMessage', json={'chat_id': chat_id, 'text': text}, timeout=SEND_TIMEOUT
        )
    except requests.RequestException as e:
        raise TelegramError(hide_secrets(f'Telegram not reached: {e}')) from None
    if not response.ok:
        try:
            description = response.json().get('description', '')
        except ValueError:  # not JSON
            description = response.text[:200]
        raise TelegramError(hide_secrets(f'Telegram refused the message ({response.status_code}): {description}'))

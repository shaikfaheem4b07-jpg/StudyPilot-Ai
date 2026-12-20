"""Encryption for stored API keys. ENCRYPTION_KEYS is a comma-separated list: the first key encrypts, all keys decrypt (rotation)."""
from cryptography.fernet import Fernet, InvalidToken, MultiFernet


class NoEncryptionKey(Exception):
    pass


def _f(app) -> MultiFernet:
    keys = [k.strip() for k in app.state.settings.encryption_keys.split(",") if k.strip()]
    if not keys:
        raise NoEncryptionKey()
    return MultiFernet([Fernet(k.encode()) for k in keys])


def encrypt(app, plaintext: str) -> str:
    return _f(app).encrypt(plaintext.encode()).decode()


def decrypt(app, token: str) -> str:
    try:
        return _f(app).decrypt(token.encode()).decode()
    except InvalidToken:
        raise ValueError("A stored API key could not be decrypted (was ENCRYPTION_KEYS changed?). Re-enter the key.") from None

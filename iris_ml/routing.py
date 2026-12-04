"""Распределение пользователей между моделями."""
import hashlib


def route(user_id, share_b, experiment):
    # Хеш закрепляет пользователя за группой A или B.
    if not 0 <= share_b <= 100: raise ValueError('share_b must be 0..100')
    bucket = int(hashlib.sha256(f'{experiment}:{user_id}'.encode()).hexdigest()[:12],16) / 16**12
    return 'B' if bucket < share_b/100 else 'A'

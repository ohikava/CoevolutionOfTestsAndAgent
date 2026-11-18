"""Bounded retries for transient provider/network failures, never solver errors."""
import errno
import re


def transient_error(error):
    message = str(error).lower()
    if any(text in message for text in (
        'budget exhausted', 'without submitting sql', 'invalid api key',
        'unauthorized', 'insufficient credits', 'insufficient funds',
        'payment required', 'forbidden', 'authentication failed',
    )):
        return False
    code = getattr(error, 'code', None) or getattr(error, 'status_code', None)
    if code in (400, 401, 402, 403, 404, 422):
        return False
    if code in (408, 429, 500, 502, 503, 504):
        return True
    if isinstance(error, TimeoutError):
        return True
    if isinstance(error, OSError) and error.errno in (
        errno.ECONNRESET, errno.ECONNREFUSED, errno.ETIMEDOUT,
        errno.EHOSTUNREACH, errno.ENETUNREACH, errno.EPIPE,
    ):
        return True
    return bool(re.search(r'\b(?:408|429|500|502|503|504)\b', message) or any(
        text in message for text in (
            'timed out', 'timeout', 'econnreset', 'econnrefused', 'enotfound',
            'eai_again', 'fetch failed', 'connection reset', 'connection refused',
            'connect error', 'connection error', 'network error', 'network unavailable',
            'rate limit', 'too many requests', 'service unavailable', 'provider unavailable',
            'overloaded', 'temporary failure in name resolution',
        )
    ))

"""Bounded retries for transient provider/network failures, never solver errors."""
import errno
import re


def transient_error(error):
    error = getattr(error, "cause", error)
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
            'rate limit', 'too many requests', 'service unavailable', 'provider unavailable', 'provider failed', 'provider error',
            'upstream error', 'stopped before completing',
            'internal server error', 'bad gateway', 'gateway timeout',
            'overloaded', 'temporary failure in name resolution',
        )
    ))


def rate_limited(error):
    error = getattr(error, 'cause', error)
    code = getattr(error, 'status_code', None) or getattr(error, 'code', None)
    response = getattr(error, 'response', None)
    code = code or getattr(response, 'status_code', None)
    message = str(error).lower()
    return str(code) == '429' or bool(re.search(r'\b429\b', message)) or any(
        text in message for text in ('too many requests', 'rate limit', 'rate_limit'))


def retry_after_seconds(error):
    """Accept Retry-After seconds or HTTP date; Pi may serialize the header in text."""
    from datetime import datetime, timezone
    from email.utils import parsedate_to_datetime
    import math
    error = getattr(error, "cause", error)
    response = getattr(error, 'response', None)
    headers = getattr(error, 'headers', None) or getattr(response, 'headers', None) or {}
    value = next((v for k, v in headers.items() if k.lower() == 'retry-after'), None)
    if value is None:
        match = re.search(r'retry[-_ ]after[\s\"\']*[:=][\s\"\']*(\d+(?:\.\d+)?)', str(error), re.I)
        value = match.group(1) if match else None
    if value is None:
        return None
    try:
        seconds = float(value)
    except (ValueError, TypeError):
        try:
            date = parsedate_to_datetime(str(value))
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            seconds = (date - datetime.now(timezone.utc)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return None
    return max(0, seconds) if math.isfinite(seconds) else None


class RateLimitGate:
    """Shared cooldown for both arms, checked before every new model attempt."""
    def __init__(self, *, clock=None, sleep=None):
        import asyncio
        import time
        self.clock = clock or time.monotonic
        self.sleep = sleep or asyncio.sleep
        self.not_before = 0

    def defer(self, seconds):
        self.not_before = max(self.not_before, self.clock() + seconds)

    async def wait(self):
        while (remaining := self.not_before - self.clock()) > 0:
            await self.sleep(remaining)


class RoleExecutionError(RuntimeError):
    """A failed model role with durable artifacts; distinct from harness/data errors."""
    def __init__(self, role, cause, directory):
        super().__init__(str(cause) or type(cause).__name__)
        self.role = role
        self.cause = cause
        self.directory = directory

    def artifact(self, name):
        path = self.directory/name
        return path if path.exists() else self.directory/'pi'/name


def behavior_failure(error):
    message = str(error).lower()
    return any(text in message for text in (
        'budget exhausted', 'without finish_', 'without submitting sql',
        'without a text answer', 'without an assistant message', 'pi run aborted',
    ))


def forbidden_error(error):
    """Recognize a provider 403 even when Pi wraps it as plain text."""
    error = getattr(error, 'cause', error)
    code = getattr(error, 'status_code', None) or getattr(error, 'code', None)
    response = getattr(error, 'response', None)
    code = code or getattr(response, 'status_code', None)
    return str(code) == '403' or bool(re.search(r'\b403\b', str(error)))

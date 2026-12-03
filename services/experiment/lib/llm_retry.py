"""Retries a model call on server-side failures only (connection errors, timeouts, HTTP 429 and 5xx).

These are infrastructure failures, not answers of the model, so they do not count toward a script's
own tries: the call waits and repeats (5, 10, 20, 40, 60, 60, ... seconds) for up to MAX_WAIT seconds,
then raises the last error. Any other error (a bad request, an unparsable answer) is raised at once.
"""

import time

import openai

MAX_WAIT = 600
RETRY = (openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError, openai.InternalServerError)


def infra(error: Exception) -> bool:
    if isinstance(error, RETRY):
        return True
    return isinstance(error, openai.APIStatusError) and getattr(error, "status_code", 0) >= 500


def create(client, **kwargs):
    waited, delay = 0, 5
    while True:
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as e:
            if not infra(e) or waited >= MAX_WAIT:
                raise
            time.sleep(delay)
            waited += delay
            delay = min(delay * 2, 60)

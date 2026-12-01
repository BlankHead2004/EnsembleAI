def run_with_retry(operation, max_retries, is_retryable, sleep, delay_for=None):
    """Call operation until it returns or a non-retryable error is raised.

    The last attempt always raises. `sleep` receives the delay in seconds.
    `delay_for(exc, default_delay)`, when given, chooses the delay for a
    retryable error, for example to honour a server's Retry-After header.
    """
    if not isinstance(max_retries, int) or isinstance(max_retries, bool) or max_retries < 1:
        raise ValueError("max_retries must be an integer of at least 1")
    delay = 1.0
    for attempt in range(max_retries):
        try:
            return operation()
        except Exception as exc:
            if not is_retryable(exc) or attempt == max_retries - 1:
                raise
            sleep(delay_for(exc, delay) if delay_for else delay)
            delay *= 2
    raise RuntimeError("retry loop exited without a result")

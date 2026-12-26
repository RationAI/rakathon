"""Origin validation for the local operator console."""

from urllib.parse import urlsplit


LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


def origin_key(value: str) -> tuple[str, str, int] | None:
    try:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            return None
        return (
            parsed.scheme,
            parsed.hostname,
            parsed.port
            if parsed.port is not None
            else (443 if parsed.scheme == "https" else 80),
        )
    except ValueError:
        return None


def permits_origin(
    origin: str | None, fetch_site: str | None, public_origin: str
) -> bool:
    if not origin:
        return fetch_site != "cross-site"
    # Embedded browsers may serialize a same-origin request as opaque. Only
    # accept this with the browser's unforgeable same-origin fetch metadata.
    if origin == "null":
        return fetch_site == "same-origin"
    actual, expected = origin_key(origin), origin_key(public_origin)
    if actual is None or expected is None:
        return False
    if actual == expected:
        return True
    scheme, host, port = actual
    expected_scheme, expected_host, expected_port = expected
    return (
        host in LOOPBACK_HOSTS
        and expected_host in LOOPBACK_HOSTS
        and scheme == expected_scheme
        and port == expected_port
    )

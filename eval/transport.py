"""JSON POST and endpoint-scoped credentials for the evaluation clients."""
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def api_key(args, default_env, official_host=None):
    """Service-specific keys can be selected explicitly for self-hosted gateways."""
    explicit = getattr(args, 'api_key_env', None)
    if getattr(args, 'backend', None) == 'vllm':
        default_env, official_host = 'VLLM_API_KEY', None
    if official_host:
        url = urlsplit(args.base_url)
        official = url.scheme == 'https' and url.hostname == official_host and url.port in (None, 443)
        if not official and not explicit:
            return None
    else:
        official = False
    name = explicit or default_env
    value = os.environ.get(name)
    if not value and (explicit or official):
        raise SystemExit(f'set {name} for this endpoint')
    return value


def post_json(url, body, headers, timeout, attempts=1):
    request = Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    for name, value in headers.items():
        # urllib copies regular headers to redirect destinations.
        request.add_unredirected_header(name, value)
    for attempt in range(1, attempts + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == attempts:
                raise
            error.close()
        except (URLError, TimeoutError):
            if attempt == attempts:
                raise
        time.sleep(30 * attempt)
    raise ValueError('attempts must be at least one')

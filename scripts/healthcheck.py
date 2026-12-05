#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Healthcheck script for checking if the server is responding.

Returns exit code 0 if healthy, 1 if unhealthy.
"""

import os
import sys
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

# ruff: noqa: T201


def get_health_url() -> str:
    """Build the health URL in the scheme this Infra serves, as `df-cli` records it in `DF_TLS_MODE`.

    `https` is served with a certificate; `external` is plain http behind a proxy that ends TLS. Without the variable
    (an install made before it existed, or set up with `ssl-on` by an older `df-cli`) the scheme is https when uvicorn
    has a TLS certificate and http otherwise. `server.services.custom_service._own_scheme` follows the same rule.
    """
    mode = os.environ.get("DF_TLS_MODE")
    if mode in {"https", "external"}:
        scheme = "https" if mode == "https" else "http"
    else:
        scheme = "https" if os.environ.get("UVICORN_SSL_CERTFILE") else "http"
    return f"{scheme}://localhost:8086/health"


def check_health() -> int:
    """Check if the infra is healthy."""
    url = get_health_url()
    try:
        # Timeout after 5 seconds
        with urlopen(url, timeout=5) as response:
            if response.status == 200:
                print(f"✓ Infra is healthy (status: {response.status})")
                return 0
            print(f"✗ Infra returned status: {response.status}", file=sys.stderr)
            return 1

    except HTTPError as e:
        print(f"✗ HTTP Error: {e.code} - {e.reason}", file=sys.stderr)
        return 1
    except URLError as e:
        print(f"✗ URL Error: {e.reason}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"✗ Unexpected error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(check_health())

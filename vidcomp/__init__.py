"""vidcomp - a talking-avatar voice assistant."""
__version__ = "0.1.0"

import os as _os

# Verify HTTPS against the Windows certificate store instead of Python's
# bundled list, so cloud voices, web search and downloads also work on
# networks that inspect TLS with their own (company) certificate.
try:
    import truststore

    truststore.inject_into_ssl()
except Exception:  # pragma: no cover
    pass

# Use the Windows proxy setting (if any) for HTTPS. Only HTTPS: local servers
# (LM Studio, Ollama, the avatar renderer) are plain http and stay direct.
if not (_os.environ.get("HTTPS_PROXY") or _os.environ.get("https_proxy")):
    try:
        import urllib.request

        _p = urllib.request.getproxies().get("https")
        if _p:
            _os.environ["HTTPS_PROXY"] = _p if "://" in _p else "http://" + _p
            _os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,::1")
    except Exception:  # pragma: no cover
        pass

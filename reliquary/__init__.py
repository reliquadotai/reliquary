__version__ = "0.1.0"

# A process serving a registry snapshot (RELIQUARY_ENV_CATALOG_FILE) grades with the grader packages its versions
# pin: their directories go first on sys.path before any env package is imported (environment.pinned_packages).
import os as _os

if _os.environ.get("RELIQUARY_ENV_CATALOG_FILE"):
    from reliquary.environment.pinned_packages import bootstrap as _bootstrap

    _bootstrap()
del _os

# agentic_swe's bytes are sealed: the harness families it predates are served from agentic.renderers at its import.
from reliquary.agentic.renderers import install_agentic_swe_hook as _install_agentic_swe_hook  # noqa: E402

_install_agentic_swe_hook()
del _install_agentic_swe_hook

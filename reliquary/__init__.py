__version__ = "0.1.0"

# A process serving a registry snapshot (RELIQUARY_ENV_CATALOG_FILE) grades with the grader packages its versions
# pin: their directories go first on sys.path before any env package is imported (environment.pinned_packages).
import os as _os

if _os.environ.get("RELIQUARY_ENV_CATALOG_FILE"):
    from reliquary.environment.pinned_packages import bootstrap as _bootstrap

    _bootstrap()
del _os

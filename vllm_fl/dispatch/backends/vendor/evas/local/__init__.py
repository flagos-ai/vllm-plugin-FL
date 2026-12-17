# Copyright (c) 2026 BAAI. All rights reserved.
"""Platform-local pure-PyTorch machinery for the evas backend.

Helpers that are not ops and so must not live in the FlagGems
``_evas/{ops,fused}`` tree: ``e4m3``, ``packed_cache``, and ``double_die``.
These were adapted from FlagGems evas helpers; the upstream sources no longer
carry them, so the plugin owns the implementations here.  The project tool
``check_evas_vendored_copies.py`` probes the carried symbols and reports the
ones without an upstream counterpart as orphaned snapshots.
"""

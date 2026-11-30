# experiments/__init__.py
"""Personal, training-free document-dewarping diagnostics (E0-E6).

This package only *imports* the shared project code (``data``, ``geometry``,
``models``, ``evaluation``) and never modifies it. Shared behaviour that an
experiment needs differently (for example batched line scoring or map
composition with border padding) is reimplemented here under its own name and
tested for exact agreement with the shared function where one exists.

Layout of a run (``runs/experiments/<run_label>/``)::

    config.json              experiment config + its SHA-256 (resume guard)
    provenance.json          code version (git commit or SOURCE_VERSION.json)
    maps/<condition>/<model_id>/<transform>/<sample_id>.npz
    cache/stripes/<sample_id>.npz
    tables/*.csv             one row per measurement, appended incrementally
    e5/inputs/<texture>/<sample_id>.png
    report.md
"""

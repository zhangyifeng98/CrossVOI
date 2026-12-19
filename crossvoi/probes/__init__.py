# -*- coding: utf-8 -*-
"""Probe modules.

Each probe exposes plain functions that take data / a
:class:`~crossvoi.core.adapter.ModelAdapter` and return numpy / pandas / JSON
serialisable results, plus a ``run(...)`` entry point used by the thin CLI
wrappers in ``project/tools/``.
"""

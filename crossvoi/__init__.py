# -*- coding: utf-8 -*-
"""crossvoi: reproducible dry-lab interpretability toolkit for the CrossVOI model.

Sub-packages
------------
``core``
    Data loading (feature caches), checkpoint/config resolution, model loading
    and the :class:`~crossvoi.core.adapter.ModelAdapter` hook layer.
``metrics``
    Numerical building blocks shared by probes (effective rank, information
    theory, statistics, bootstrap, permutation nulls).
``probes``
    High-level measurement routines; each consumes a ``ModelAdapter`` (or
    extracted shards) and returns plain Python / numpy / DataFrame results.
``report``
    CV reports with bootstrap CIs, independent-test scoring, split statistics,
    figures, tables and export helpers shared by probe CLIs.

The package is intentionally *not* installed with pip: put the ``project/``
directory on ``sys.path`` (the existing ``_paths.bootstrap()`` helper does
this) and ``import crossvoi``.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]

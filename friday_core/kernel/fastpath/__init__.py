"""friday_core/kernel/fastpath/__init__.py

FastPath workflow caching and promotion package.
Identifies repeated commands and executes them directly on the FVPU.
"""
from friday_core.kernel.fastpath.matcher import FastPathMatcher
from friday_core.kernel.fastpath.cache import FastPathCache
from friday_core.kernel.fastpath.promoter import FastPathPromoter

__all__ = ["FastPathMatcher", "FastPathCache", "FastPathPromoter"]

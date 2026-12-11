"""Persistent XLA compilation cache: process-independent shape-stable caching.

XLA normally recompiles every (batch, horizon, shape) combination in every
process.  Enabling the persistent cache makes compilation a one-time cost per
shape across ALL runs on this machine (stored in ~/.jax_compile_cache).
Call ``enable()`` before any jax computation.
"""
import os


def enable(cache_dir: str | None = None):
  cache_dir = cache_dir or os.path.expanduser("~/.jax_compile_cache")
  os.makedirs(cache_dir, exist_ok=True)
  import jax
  jax.config.update("jax_compilation_cache_dir", cache_dir)
  jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
  jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
  return cache_dir

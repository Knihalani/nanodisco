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
  # JAX latches "persistent cache unused" at the FIRST compile of the process.
  # If anything was compiled before enable() (agent init, eager jnp ops), the
  # cache would otherwise be silently off for the whole run; re-arm it.
  try:
    from jax._src import compilation_cache as _jcc
    if getattr(_jcc, "_cache_checked", False) and not getattr(_jcc, "_cache_used", True):
      _jcc.reset_cache()
  except Exception:  # private API; best effort
    pass
  return cache_dir


def enable_if_unset():
  """Enable the persistent cache unless the caller already configured one or
  opted out with ND_COMPILE_CACHE=0.  Bitwise-neutral: a cached executable is
  the serialized result of the identical compilation."""
  import jax
  if os.environ.get("ND_COMPILE_CACHE", "1") == "0":
    return None
  if jax.config.jax_compilation_cache_dir:
    return jax.config.jax_compilation_cache_dir
  return enable(os.environ.get("ND_COMPILE_CACHE_DIR"))

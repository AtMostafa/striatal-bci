"Generic disk-caching for session-based preprocessing functions."
import functools
import hashlib
import inspect
import pickle
import warnings
from pathlib import Path


def _hash_text(text: str) -> str:
    "stable sha256 of a string"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _func_version(func) -> str:
    """Hash of the function's source code, used to invalidate the cache when
    the function definition changes. Falls back to the qualified name if the
    source is unavailable (e.g. defined interactively)."""
    try:
        src = inspect.getsource(func)
    except (OSError, TypeError):
        src = func.__qualname__
    return _hash_text(src)


def _resolve_session_path(session) -> Path:
    """Directory in which to store the cache. Uses ``session.session_path`` if
    present (a `dataTools.bci_session`), otherwise treats the argument itself
    as a path/str."""
    path = getattr(session, "session_path", None)
    if path is None:
        path = session
    return Path(path)


def _params_repr(func, args, kwargs, session_param) -> str:
    """Deterministic, readable representation of the call parameters, excluding
    the session argument. Defaults are applied so that ``f(session)`` and
    ``f(session, pca_dims=10)`` produce the same key."""
    bound = inspect.signature(func).bind(*args, **kwargs)
    bound.apply_defaults()
    params = dict(bound.arguments)
    params.pop(session_param, None)
    return repr({k: params[k] for k in sorted(params)})


def _profile_repr(session) -> str | None:
    """Deterministic representation of the session's profile row, so that editing the
    profile invalidates the caches derived from it.

    Returns ``None`` when the profile cannot be read, in which case the check is skipped.
    """
    from . import profileTools

    name = getattr(session, "session", None) or Path(session).name
    row = profileTools.profile.get_session_row(name)
    if row is None:
        return None
    normalised = {
        key: float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else val
        for key, val in row.items()
    }
    return repr({key: normalised[key] for key in sorted(normalised)})


def session_cache(_func=None, *, cache_name=None, session_arg=0, verbose=False):
    """Decorator: cache a session-based function's output to a pickle in the
    session directory.

    On every call the cache is reused only if all four hold:
      1. the pickle file exists in the session directory,
      2. the call parameters match those stored in the pickle,
      3. the function's source code matches the version stored in the pickle,
      4. the session's profile row matches the one stored in the pickle.
    Otherwise the function is rerun and the pickle is overwritten.

    The wrapped function gains two keywords:
      - ``force_recompute=True`` bypasses the read but still refreshes (writes)
        the cache.
      - ``no_cache=True`` skips caching altogether: neither reads nor writes the
        pickle, just runs the function and returns its result.

    Parameters
    ----------
    cache_name : str, optional
        Pickle filename. Defaults to ``f"{func.__name__}_cache.p"``.
    session_arg : int | str
        Position (int) or name (str) of the session argument used to locate the
        cache directory and excluded from the parameter key. Default 0.
    verbose : bool
        Print on cache hit/write.

    Usage
    -----
        @session_cache
        def frbci_preprocess(session, pca_dims=10, bci_rate_sum=True): ...

        @session_cache(cache_name="my_cache.p")
        def other(session, ...): ...
    """
    def decorator(func):
        param_names = list(inspect.signature(func).parameters)
        session_param = (
            param_names[session_arg] if isinstance(session_arg, int) else session_arg
        )

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            force = kwargs.pop("force_recompute", False)
            no_cache = kwargs.pop("no_cache", False)

            if no_cache:
                return func(*args, **kwargs)

            if session_param in kwargs:
                session = kwargs[session_param]
            else:
                session = args[param_names.index(session_param)]
            cache_file = _resolve_session_path(session) / (
                cache_name or f"{func.__name__}_cache.p"
            )

            func_version = _func_version(func)
            params_repr = _params_repr(func, args, kwargs, session_param)
            params_hash = _hash_text(params_repr)
            profile_repr = _profile_repr(session)

            if not force and cache_file.exists():
                try:
                    with cache_file.open("rb") as f:
                        cached = pickle.load(f)
                    if (
                        cached.get("func_version") == func_version
                        and cached.get("params_hash") == params_hash
                        and cached.get("profile_repr") == profile_repr
                    ):
                        if verbose:
                            print(f"[session_cache] hit: {func.__name__} <- {cache_file}")
                        return cached["result"]
                except Exception as e:  # noqa: BLE001 - corrupt/stale cache, just recompute
                    warnings.warn(f"[session_cache] could not read {cache_file}: {e}")

            result = func(*args, **kwargs)

            payload = {
                "func_name": func.__name__,
                "func_version": func_version,
                "params_hash": params_hash,
                "params_repr": params_repr,
                "profile_repr": profile_repr,
                "result": result,
            }
            try:
                with cache_file.open("wb") as f:
                    pickle.dump(payload, f)
                try:
                    cache_file.chmod(0o664)  # group-writable: shared /data, multiple users
                except OSError:
                    pass  # not the file's owner (e.g. overwriting another user's cache); skip
                if verbose:
                    print(f"[session_cache] wrote: {func.__name__} -> {cache_file}")
            except Exception as e:  # noqa: BLE001 - caching is best-effort
                warnings.warn(f"[session_cache] could not write {cache_file}: {e}")

            return result

        return wrapper

    # support both @session_cache and @session_cache(...)
    if callable(_func):
        return decorator(_func)
    return decorator

"""Settings page: inspect safe configuration and persist mutable overrides.

Read-only settings come from the environment/``.env`` (paths, host, token
presence, logging). Mutable, non-secret review settings are validated, saved
transactionally to the SQLite ``app_settings`` table and applied on the next
run through :func:`reviewguard.config.apply_setting_overrides`.
"""

from __future__ import annotations

import logging
from typing import Any

import streamlit as st

from reviewguard import __version__
from reviewguard.config import (
    MUTABLE_SETTING_SPECS,
    SettingValidationError,
    Settings,
    parse_setting_override,
    validate_setting_overrides,
)
from reviewguard.storage import SettingsRepository, StorageError
from reviewguard.ui.common import open_database, persisted_override_keys
from reviewguard.ui.review import _code

logger = logging.getLogger(__name__)

_FLASH_KEY = "settings_flash"
_PENDING_RESET_KEY = "settings_pending_reset"


def _widget_key(setting_key: str) -> str:
    return f"settings_{setting_key}"


def _current_override_count(repository: SettingsRepository) -> tuple[int, str | None]:
    try:
        values = repository.get_all()
    except StorageError as exc:
        return 0, str(exc)
    except Exception as exc:  # defensive: database errors must not crash settings
        logger.exception("Unexpected error while reading persisted settings")
        return 0, f"{exc.__class__.__name__}: {exc}"
    mutable = set(persisted_override_keys())
    return sum(1 for key in values if key in mutable), None


def _render_read_only(settings: Settings, override_count: int, db_error: str | None) -> None:
    st.markdown("### Read-only settings")
    st.caption(
        "These values come from environment variables / .env and cannot be changed here. "
        "Only non-secret values are displayed; GitHub tokens are never shown."
    )
    token_status = "Configured (value never displayed)" if settings.github_token else "Not configured"
    rows = (
        ("Ollama host", settings.ollama_host),
        ("GitHub token", token_status),
        ("Application environment", settings.app_env),
        ("Log level", settings.log_level),
        ("Log folder", str(settings.log_dir)),
        ("Benchmark dataset path", str(settings.benchmark_dataset_path)),
        ("Benchmark results directory", str(settings.benchmark_results_dir)),
        ("SQLite database path", str(settings.database_path)),
        ("Application version", __version__),
    )
    st.dataframe(
        [
            {"Setting": label, "Value": value, "Mode": "Read-only"}
            for label, value in rows
        ],
        hide_index=True,
    )
    if db_error is not None:
        st.warning(
            f"Persisted settings could not be read from SQLite: {db_error}. "
            "Environment configuration is shown; saving changes is unavailable until the database is reachable."
        )
    else:
        st.caption(
            f"Active persisted non-secret overrides in SQLite: {override_count}. "
            "Unset overrides fall back to .env/environment values."
        )
    st.caption(
        "Secrets such as GITHUB_TOKEN are read from the environment/.env only and are never "
        "stored in SQLite, logged, or displayed."
    )


def _render_mutable_inputs(settings: Settings) -> dict[str, Any]:
    st.markdown("### Mutable review settings")
    st.caption(
        "Changes are validated, saved to the local SQLite database and applied to future "
        "reviews, benchmarks and reports. Saving does not edit .env."
    )
    submitted: dict[str, Any] = {}
    with st.container(border=True):
        for spec in MUTABLE_SETTING_SPECS:
            key = _widget_key(spec.key)
            current = getattr(settings, spec.attribute)
            if spec.kind == "text":
                submitted[spec.key] = st.text_input(
                    spec.label,
                    value=str(current),
                    key=key,
                    help=spec.help,
                )
            elif spec.kind == "int":
                submitted[spec.key] = st.number_input(
                    spec.label,
                    min_value=int(spec.minimum if spec.minimum is not None else 0),
                    max_value=int(spec.maximum) if spec.maximum is not None else None,
                    value=int(current),
                    step=1,
                    key=key,
                    help=spec.help,
                )
            else:
                submitted[spec.key] = st.number_input(
                    spec.label,
                    min_value=float(spec.minimum if spec.minimum is not None else 0.0),
                    max_value=float(spec.maximum) if spec.maximum is not None else None,
                    value=float(current),
                    step=0.05 if spec.kind == "probability" else 1.0,
                    key=key,
                    help=spec.help,
                )
    return submitted


def _validate_submission(submitted: dict[str, Any]) -> tuple[dict[str, object], list[str]]:
    parsed: dict[str, object] = {}
    errors: list[str] = []
    for key, raw in submitted.items():
        try:
            parsed[key] = parse_setting_override(key, raw)
        except SettingValidationError as exc:
            errors.append(str(exc))
    if not errors:
        try:
            validate_setting_overrides({key: str(value) for key, value in parsed.items()})
        except SettingValidationError as exc:
            errors.append(str(exc))
    return parsed, errors


def render_settings_page(settings: Settings) -> None:
    """Render the Settings page without exposing secrets."""
    flash = st.session_state.pop(_FLASH_KEY, None)
    st.markdown("## ⚙️ Settings")
    st.caption(
        "ReviewGuard AI runs locally with safe, non-secret configuration. Environment variables "
        "and .env remain the fallback; optional review overrides are persisted in SQLite."
    )
    if isinstance(flash, tuple) and len(flash) == 2:
        level, message = flash
        if level == "success":
            st.success(message)
        elif level == "warning":
            st.warning(message)
        else:
            st.error(message)
    if st.session_state.pop(_PENDING_RESET_KEY, False):
        # Clear widget state before the inputs are created on this rerun.
        for key in persisted_override_keys():
            st.session_state.pop(_widget_key(key), None)

    database = open_database(settings)
    repository = SettingsRepository(database)
    override_count, db_error = _current_override_count(repository)
    _render_read_only(settings, override_count, db_error)
    submitted = _render_mutable_inputs(settings)

    col_save, col_reset = st.columns(2)
    save_clicked = col_save.button(
        "Save settings",
        key="settings_save_button",
        type="primary",
    )
    reset_clicked = col_reset.button(
        "Reset saved overrides",
        key="settings_reset_button",
        help="Remove persisted SQLite overrides and fall back to .env/environment values.",
    )

    if save_clicked:
        parsed, errors = _validate_submission(submitted)
        if errors:
            for error in errors:
                st.error(f"Settings were not saved: {error}")
        else:
            values = {key: str(value) for key, value in parsed.items()}
            try:
                repository.set_many(values)
            except StorageError as exc:
                logger.error("Could not persist settings to SQLite: %s", exc)
                st.error(f"Settings could not be saved to SQLite: {exc}")
            except Exception as exc:
                logger.exception("Unexpected error while persisting settings")
                st.error(f"Settings could not be saved: {exc.__class__.__name__}: {exc}")
            else:
                keys = ", ".join(sorted(values))
                logger.info("Persisted %d non-secret setting override(s)", len(values))
                st.session_state[_FLASH_KEY] = (
                    "success",
                    f"Settings saved to SQLite and applied ({len(values)} value(s)): {keys}. "
                    "Unset values continue to use .env/environment configuration.",
                )
                st.rerun()

    if reset_clicked:
        try:
            for key in persisted_override_keys():
                repository.delete(key)
        except StorageError as exc:
            logger.error("Could not reset persisted settings: %s", exc)
            st.error(f"Saved settings could not be reset: {exc}")
        except Exception as exc:
            logger.exception("Unexpected error while resetting settings")
            st.error(f"Saved settings could not be reset: {exc.__class__.__name__}: {exc}")
        else:
            st.session_state[_PENDING_RESET_KEY] = True
            st.session_state[_FLASH_KEY] = (
                "success",
                "Saved overrides were removed from SQLite; environment/.env values apply again.",
            )
            logger.info("Removed persisted non-secret setting overrides")
            st.rerun()

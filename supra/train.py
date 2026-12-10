"""Canonical installed training entry using the shared isolated dispatcher."""
from __future__ import annotations


def _archived_resume(argv):
    """A FULL resume keeps the backend its configuration names: ``supra`` is the archived cycle28 one."""
    import json
    from pathlib import Path
    def value(flag):
        for index, item in enumerate(argv):
            if item == flag:
                return argv[index + 1] if index + 1 < len(argv) else None
            if item.startswith(flag + "="):
                return item.split("=", 1)[1]
        return None
    path = value("--config")
    if value("--resume") is None or path is None:
        return False
    try:
        config = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return False
    return isinstance(config, dict) and config.get("backend") == "supra"


def main(argv=None):
    import sys
    from particle_sliders.session_cli import main as dispatch
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--profile" not in argv:
        from importlib.metadata import entry_points
        if entry_points(group="particle_sliders.training_profiles", name="supra"):
            selected = "supra_cycle28" if _archived_resume(argv) else "supra"
        else:
            selected = "supra_hndl"
        argv = ["--profile", selected, *argv]
    return dispatch(["train", *argv])


if __name__ == "__main__":
    raise SystemExit(main())

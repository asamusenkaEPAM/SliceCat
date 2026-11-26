"""Repository entry point for the portable papercraft implementation."""

from pathlib import Path

_source = Path(__file__).resolve().parents[1] / "skills/pure-python-papercraft/scripts" / Path(__file__).name
__file__ = str(_source)
exec(compile(_source.read_bytes(), __file__, "exec"))

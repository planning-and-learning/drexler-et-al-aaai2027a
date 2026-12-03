"""Typed route payloads for prove nodes."""

from __future__ import annotations

from typing import Literal

GeneratorProveRoute = Literal["ok", "solved", "unsolved", "failed"]
AdversaryProveRoute = Literal["ok", "likely", "unlikely", "inconclusive", "unsolved", "failed"]

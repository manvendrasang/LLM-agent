"""Schema versions for the SQLite files this project writes.

``CREATE TABLE IF NOT EXISTS`` gets a first install right and a second change
wrong: a column added to the code never appears in the existing file, and the
failure arrives at query time with a confusing message. SQLite has a version
number per file (``PRAGMA user_version``), so the stores record which schema
they created and every later change is a numbered step applied in order.

A file newer than the code is refused rather than half-read: an old checkout
must not silently drop columns a newer one wrote.
"""

from __future__ import annotations

import sqlite3
from typing import Callable, Sequence

Step = Callable[[sqlite3.Connection], None]


class SchemaTooNew(RuntimeError):
    """The database was written by a newer version of the code."""


def schema_version(connection: sqlite3.Connection) -> int:
    row = connection.execute("PRAGMA user_version").fetchone()
    return int(row[0]) if row else 0


def migrate(
    connection: sqlite3.Connection,
    *,
    name: str,
    steps: Sequence[Step],
    version: int | None = None,
) -> int:
    """Apply the pending steps and return the resulting schema version.

    ``steps[i]`` upgrades the file from version ``i`` to ``i + 1``; creation of
    the current schema is step 0, written with ``IF NOT EXISTS`` so an
    unversioned file from before this module existed upgrades in place.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    target = len(steps) if version is None else version
    if target < 0 or target > len(steps):
        raise ValueError("version is outside the declared steps")

    current = schema_version(connection)
    if current > target:
        raise SchemaTooNew(
            f"{name}: database is at schema {current}, this build knows "
            f"{target}; upgrade the code, or copy the data and start a new file"
        )
    for index in range(current, target):
        steps[index](connection)
        connection.execute(f"PRAGMA user_version = {index + 1}")
    return target

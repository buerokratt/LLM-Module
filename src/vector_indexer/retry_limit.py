"""Limit how often the indexer retries the same CKB data.

The agency hash is saved only after a fully successful run, so the hourly sync
starts the indexer again after every failure. On 26-27 November 2026 a run that
re-indexed the whole knowledge base failed 20 times in a row, each time sending
every chunk to the LLM again.

A run is counted when it starts sending documents to the LLM, before the first
request, so a run killed on the way (e.g. out of memory) still counts. Runs that
stop earlier (no changes, change detection or a connection unavailable) cost
nothing and are not counted. A fully successful run clears the record; so does
new CKB data, which has another hash. A run stopped by the connection's budget
takes its count back (exit 7): the next runs are stopped before any LLM call
until the connection can spend again.
"""

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

from loki_logger import LokiLogger

logger = LokiLogger(service_name="indexer-retry-limit")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class AttemptRecord:
    """Runs counted for one CKB data hash."""

    data_hash: str
    attempts: int
    last_attempt_at: datetime


class RetryLimit:
    """Counts the runs for one CKB data hash in a file kept between runs.

    After ``max_attempts`` counted runs, a run for the same data hash may start
    only once ``cooldown`` has passed since the last one.
    """

    def __init__(
        self,
        state_file: Path,
        data_hash: str,
        max_attempts: int,
        cooldown: timedelta,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self.state_file = state_file
        self.data_hash = data_hash
        self.max_attempts = max_attempts
        self.cooldown = cooldown
        self._clock = clock
        self._counted_this_run = False

    def _read(self) -> Optional[AttemptRecord]:
        """The record for this data hash, or None if there is none."""
        try:
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as e:
            # Counting starts again rather than blocking indexing for good; a
            # file that cannot be read cannot be written either, and then
            # record_attempt() stops the run before the LLM is used.
            logger.warning(f"Indexer attempt record unreadable, starting over: {e}")
            return None
        if not isinstance(raw, dict) or raw.get("data_hash") != self.data_hash:
            return None
        try:
            return AttemptRecord(
                data_hash=self.data_hash,
                attempts=int(raw["attempts"]),
                last_attempt_at=datetime.fromisoformat(raw["last_attempt_at"]),
            )
        except (KeyError, TypeError, ValueError) as e:
            logger.warning(f"Indexer attempt record invalid, starting over: {e}")
            return None

    def blocked_until(self) -> Optional[datetime]:
        """When a run for this data hash may start next, or None if now."""
        record = self._read()
        if record is None or record.attempts < self.max_attempts:
            return None
        next_allowed = record.last_attempt_at + self.cooldown
        return next_allowed if self._clock() < next_allowed else None

    def record_attempt(self) -> int:
        """Count a run that is about to send documents to the LLM.

        Returns:
            The number of runs counted for this data hash, this one included.

        Raises:
            OSError: The record could not be written. The run must then stop:
                an uncounted run could repeat without limit.
        """
        record = self._read()
        attempts = (record.attempts if record else 0) + 1
        payload = {
            "data_hash": self.data_hash,
            "attempts": attempts,
            "last_attempt_at": self._clock().isoformat(),
        }
        self._write(payload)
        self._counted_this_run = True
        return attempts

    def _write(self, payload: dict) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        # Written aside and renamed, so a run killed mid-write leaves no
        # half-written record behind.
        temporary = self.state_file.with_name(self.state_file.name + ".tmp")
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        temporary.replace(self.state_file)

    def uncount_this_run(self) -> None:
        """Take back this run's count: it was stopped by the connection's budget.

        Such a run says nothing about the data, and the runs after it are
        stopped before any LLM call until the connection can spend again, so
        they cannot loop. Counting it would block the data for the cooldown
        once the budget is raised.
        """
        if not self._counted_this_run:
            return
        self._counted_this_run = False
        record = self._read()
        try:
            if record is None or record.attempts <= 1:
                self.state_file.unlink(missing_ok=True)
            else:
                self._write(
                    {
                        "data_hash": self.data_hash,
                        "attempts": record.attempts - 1,
                        "last_attempt_at": record.last_attempt_at.isoformat(),
                    }
                )
        except OSError as e:
            logger.warning(f"Could not take back the indexer attempt count: {e}")

    def clear(self) -> None:
        """Forget the counted runs, after a fully successful one."""
        try:
            self.state_file.unlink(missing_ok=True)
        except OSError as e:
            logger.warning(f"Could not clear the indexer attempt record: {e}")

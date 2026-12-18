"""The vector indexer never re-indexes everything because change detection broke,
and does not retry the same CKB data without limit.

Incident of 26-27 November 2026: S3_FERRY_URL never reached the indexer
(CronManager runs job scripts with an empty environment), change detection
failed, and the indexer fell back to sending every document to the LLM. The run
did not succeed, so the agency hash stayed unsaved and the hourly sync repeated
the full re-index 20 times.

Covers:
- create_diff_config(): S3_FERRY_URL comes from constants.ini; DVC is optional
- S3FerryClient.download_metadata(): only a 404 means "first run"
- DiffDetector.get_changed_files(): errors raise instead of returning every file
- process_all_documents() and main(): a DiffError indexes nothing, exit 5
- process_all_documents(): documents already complete in Qdrant are not sent
  to the LLM again (no record, e.g. a 404 from a wrong S3Ferry path, or a stale
  one); an unreadable Qdrant processes nothing
- RetryLimit and main(): runs per data hash are limited, exit 6
- main(): a connection inactive or over its budget is not indexed, before the
  run or once a call is refused during it, exit 7
"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Like cron-manager's PYTHONPATH (for `diff_identifier`); appended so that
# src/vector_indexer/models.py does not shadow the src/models package.
sys.path.append(str(Path(__file__).resolve().parent.parent / "src" / "vector_indexer"))

from src import constants_loader  # noqa: E402
from vector_indexer import main_indexer  # noqa: E402
from vector_indexer.diff_identifier import (  # noqa: E402
    DiffConfig,
    DiffDetector,
    DiffError,
    S3FerryClient,
    create_diff_config,
)
from vector_indexer.models import ProcessingStats  # noqa: E402
from vector_indexer.qdrant_manager import QdrantOperationError  # noqa: E402
from vector_indexer.retry_limit import RetryLimit  # noqa: E402

S3_FERRY_URL = "http://s3-ferry.test:3000/v1/files/copy"
DVC_ENV = {
    "S3_DATA_BUCKET_NAME": "bucket",
    "S3_DATA_BUCKET_PATH": "resources",
    "S3_ENDPOINT_URL": "http://s3.test:8333",
    "S3_ACCESS_KEY_ID": "test-key-id",
    "S3_SECRET_ACCESS_KEY": "test-secret",
}


@pytest.fixture
def no_dvc_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in DVC_ENV:
        monkeypatch.delenv(name, raising=False)


def _config(dvc: bool = False) -> DiffConfig:
    extra = (
        {
            "dvc_remote_url": "s3://bucket/resources/datasets/dvc-cache",
            "s3_endpoint_url": "http://s3.test:8333",
            "s3_access_key_id": "test-key-id",
            "s3_secret_access_key": "test-secret",
        }
        if dvc
        else {}
    )
    return DiffConfig(
        s3_ferry_url=S3_FERRY_URL,
        metadata_s3_path="datasets/processed-metadata.json",
        datasets_path="/tmp/datasets",
        max_retries=1,  # no backoff sleeps
        **extra,
    )


# ---------------------------------------------------------------------------
# create_diff_config
# ---------------------------------------------------------------------------


class TestCreateDiffConfig:
    def test_missing_s3_ferry_url_in_constants_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delitem(constants_loader._CONSTANTS, "S3_FERRY_URL", raising=False)
        # Even if it is in the environment: CronManager jobs never see it there.
        monkeypatch.setenv("S3_FERRY_URL", S3_FERRY_URL)

        with pytest.raises(DiffError, match="S3_FERRY_URL"):
            create_diff_config()

    def test_s3_ferry_url_from_constants_and_no_dvc(
        self, monkeypatch: pytest.MonkeyPatch, no_dvc_env: None
    ) -> None:
        monkeypatch.setitem(constants_loader._CONSTANTS, "S3_FERRY_URL", S3_FERRY_URL)

        config = create_diff_config()

        assert config.s3_ferry_url == S3_FERRY_URL
        assert config.metadata_s3_path == "datasets/processed-metadata.json"
        assert not config.dvc_enabled

    def test_dvc_enabled_when_all_its_settings_are_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(constants_loader._CONSTANTS, "S3_FERRY_URL", S3_FERRY_URL)
        for name, value in DVC_ENV.items():
            monkeypatch.setenv(name, value)

        config = create_diff_config()

        assert config.dvc_enabled
        assert config.dvc_remote_url == "s3://bucket/resources/datasets/dvc-cache"

    def test_one_missing_dvc_setting_disables_dvc_only(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(constants_loader._CONSTANTS, "S3_FERRY_URL", S3_FERRY_URL)
        for name, value in DVC_ENV.items():
            monkeypatch.setenv(name, value)
        monkeypatch.delenv("S3_SECRET_ACCESS_KEY")

        config = create_diff_config()

        assert not config.dvc_enabled
        assert config.s3_ferry_url == S3_FERRY_URL


# ---------------------------------------------------------------------------
# S3FerryClient.download_metadata
# ---------------------------------------------------------------------------


def _ferry_client(tmp_path: Path, transfer: MagicMock) -> S3FerryClient:
    client = S3FerryClient(_config())
    download = tmp_path / "download.json"
    download.write_text("")
    client._create_temp_file = lambda: str(download)  # type: ignore[method-assign]
    client._cleanup_temp_file = lambda _path: None  # type: ignore[method-assign]
    client.s3_ferry.transfer_file = transfer  # type: ignore[method-assign]
    return client


class TestDownloadMetadata:
    @pytest.mark.asyncio
    async def test_404_is_a_first_run(self, tmp_path: Path) -> None:
        transfer = MagicMock(return_value=SimpleNamespace(status_code=404, text=""))

        assert await _ferry_client(tmp_path, transfer).download_metadata() is None

    @pytest.mark.asyncio
    async def test_server_error_raises_instead_of_first_run(
        self, tmp_path: Path
    ) -> None:
        transfer = MagicMock(
            return_value=SimpleNamespace(status_code=500, text="Internal server error")
        )

        with pytest.raises(DiffError, match="500"):
            await _ferry_client(tmp_path, transfer).download_metadata()

    @pytest.mark.asyncio
    async def test_unreachable_s3_ferry_raises(self, tmp_path: Path) -> None:
        transfer = MagicMock(side_effect=ConnectionError("connection refused"))

        with pytest.raises(DiffError, match="connection refused"):
            await _ferry_client(tmp_path, transfer).download_metadata()


# ---------------------------------------------------------------------------
# DiffDetector.get_changed_files
# ---------------------------------------------------------------------------


class TestGetChangedFiles:
    @pytest.mark.asyncio
    async def test_metadata_failure_raises_without_listing_every_file(self) -> None:
        detector = DiffDetector(_config())
        version_manager = MagicMock()
        version_manager.get_processed_files_metadata = AsyncMock(
            side_effect=DiffError("S3Ferry metadata download failed: 500")
        )
        detector.version_manager = version_manager

        with pytest.raises(DiffError, match="500"):
            await detector.get_changed_files()

        version_manager.scan_current_files.assert_not_called()

    @pytest.mark.asyncio
    async def test_failed_dvc_initialization_does_not_stop_change_detection(
        self,
    ) -> None:
        detector = DiffDetector(_config(dvc=True))
        version_manager = MagicMock()
        version_manager.get_processed_files_metadata = AsyncMock(return_value=None)
        version_manager.is_dvc_initialized.return_value = False
        version_manager.initialize_dvc = AsyncMock(side_effect=DiffError("no dvc"))
        version_manager.scan_current_files.return_value = {
            "hash-a": "datasets/a/cleaned.txt"
        }
        detector.version_manager = version_manager

        result = await detector.get_changed_files()

        assert result.is_first_run
        assert result.new_files == ["datasets/a/cleaned.txt"]

    @pytest.mark.asyncio
    async def test_dvc_not_initialized_when_not_configured(self) -> None:
        detector = DiffDetector(_config(dvc=False))
        version_manager = MagicMock()
        version_manager.get_processed_files_metadata = AsyncMock(return_value=None)
        version_manager.is_dvc_initialized.return_value = False
        version_manager.initialize_dvc = AsyncMock()
        version_manager.scan_current_files.return_value = {}
        detector.version_manager = version_manager

        await detector.get_changed_files()

        version_manager.initialize_dvc.assert_not_awaited()


# ---------------------------------------------------------------------------
# process_all_documents
# ---------------------------------------------------------------------------


class FakeQdrant:
    def __init__(self, *_args: Any) -> None:
        self.ensure_collections_exist = AsyncMock()

    async def __aenter__(self) -> "FakeQdrant":
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None


def _bare_indexer() -> Any:
    indexer = object.__new__(main_indexer.VectorIndexer)
    indexer.config = SimpleNamespace(max_concurrent_documents=2)
    indexer.signed_url = None
    indexer.stats = ProcessingStats()
    indexer.error_logger = MagicMock()
    indexer.api_client = SimpleNamespace(close=AsyncMock())
    indexer.document_loader = MagicMock()
    indexer._process_documents = AsyncMock(return_value=([], {}))
    return indexer


class TestProcessAllDocuments:
    @pytest.mark.asyncio
    async def test_diff_error_indexes_nothing(self) -> None:
        indexer = _bare_indexer()
        detector = MagicMock()
        detector.get_changed_files = AsyncMock(side_effect=DiffError("S3Ferry down"))

        with (
            patch.object(main_indexer, "QdrantManager", FakeQdrant),
            patch.object(main_indexer, "DiffDetector", return_value=detector),
            patch.object(main_indexer, "create_diff_config", return_value=None),
            pytest.raises(DiffError),
        ):
            await indexer.process_all_documents()

        indexer.document_loader.discover_all_documents.assert_not_called()
        indexer._process_documents.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_missing_configuration_indexes_nothing(self) -> None:
        indexer = _bare_indexer()

        with (
            patch.object(main_indexer, "QdrantManager", FakeQdrant),
            patch.object(
                main_indexer,
                "create_diff_config",
                side_effect=DiffError("Change detection is not configured"),
            ),
            pytest.raises(DiffError),
        ):
            await indexer.process_all_documents()

        indexer.document_loader.discover_all_documents.assert_not_called()
        indexer._process_documents.assert_not_awaited()


# ---------------------------------------------------------------------------
# process_all_documents: a first run skips documents already in Qdrant
# ---------------------------------------------------------------------------


DOC_A = SimpleNamespace(
    document_hash="hash-a", cleaned_txt_path="datasets/a/cleaned.txt"
)
DOC_B = SimpleNamespace(
    document_hash="hash-b", cleaned_txt_path="datasets/b/cleaned.txt"
)


class FirstRunQdrant(FakeQdrant):
    """Qdrant holding all chunks of the documents in ``complete``."""

    def __init__(self, complete: dict, point_count: int = 0) -> None:
        super().__init__()
        stored = (
            [
                main_indexer.StoredEmbeddings(
                    collection="contextual_chunks_azure",
                    platform="azure",
                    embedding_model="text-embedding-3-large",
                    vector_dimensions=3072,
                    point_count=point_count,
                )
            ]
            if point_count
            else []
        )
        self.get_stored_embeddings = AsyncMock(return_value=stored)
        self.count_document_chunks = AsyncMock(
            side_effect=lambda _collection, document_hash: complete.get(document_hash)
        )


async def _first_run(
    qdrant: Any, processed: List[Any], is_first_run: bool = True
) -> tuple:
    """Run process_all_documents on A and B; ``processed`` succeed in it."""
    indexer = _bare_indexer()
    indexer._filter_documents_by_paths = lambda paths: [
        doc for doc in (DOC_A, DOC_B) if doc.cleaned_txt_path in paths
    ]
    indexer._check_indexing_embedding_model = AsyncMock()
    indexer._process_documents = AsyncMock(
        return_value=(
            processed,
            {doc.document_hash: {"chunk_count": 2} for doc in processed},
        )
    )
    indexer._cleanup_datasets = MagicMock()
    indexer._log_final_summary = MagicMock()
    detector = MagicMock()
    detector.get_changed_files = AsyncMock(
        return_value=main_indexer.DiffResult(
            new_files=[DOC_A.cleaned_txt_path, DOC_B.cleaned_txt_path],
            total_files_scanned=2,
            previously_processed_count=0,
            is_first_run=is_first_run,
        )
    )
    detector.mark_files_processed = AsyncMock()
    with (
        patch.object(main_indexer, "QdrantManager", return_value=qdrant),
        patch.object(main_indexer, "DiffDetector", return_value=detector),
        patch.object(main_indexer, "create_diff_config", return_value=None),
    ):
        stats = await indexer.process_all_documents()
    return indexer, detector, stats


class TestFirstRunSkipsIndexedDocuments:
    @pytest.mark.asyncio
    async def test_only_documents_missing_from_qdrant_go_to_the_llm(self) -> None:
        qdrant = FirstRunQdrant({"hash-a": 3}, point_count=3)

        indexer, detector, stats = await _first_run(qdrant, processed=[DOC_B])

        indexer._process_documents.assert_awaited_once()
        assert indexer._process_documents.await_args.args[0] == [DOC_B]
        detector.mark_files_processed.assert_awaited_once()
        paths = detector.mark_files_processed.await_args.args[0]
        assert paths == [DOC_A.cleaned_txt_path, DOC_B.cleaned_txt_path]
        assert detector.mark_files_processed.await_args.kwargs["chunks_info"] == {
            "hash-a": {"chunk_count": 3},
            "hash-b": {"chunk_count": 2},
        }
        assert stats.documents_processed == 1  # A; B is counted by _process_documents

    @pytest.mark.asyncio
    async def test_everything_indexed_calls_no_llm(self) -> None:
        qdrant = FirstRunQdrant({"hash-a": 3, "hash-b": 1}, point_count=4)

        indexer, detector, _ = await _first_run(qdrant, processed=[])

        indexer._process_documents.assert_not_awaited()
        indexer._check_indexing_embedding_model.assert_not_awaited()
        paths = detector.mark_files_processed.await_args.args[0]
        assert paths == [DOC_A.cleaned_txt_path, DOC_B.cleaned_txt_path]

    @pytest.mark.asyncio
    async def test_empty_knowledge_base_processes_everything(self) -> None:
        qdrant = FirstRunQdrant({}, point_count=0)

        indexer, _, _ = await _first_run(qdrant, processed=[DOC_A, DOC_B])

        assert indexer._process_documents.await_args.args[0] == [DOC_A, DOC_B]
        qdrant.count_document_chunks.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_unreadable_qdrant_processes_nothing(self) -> None:
        qdrant = FirstRunQdrant({})
        qdrant.get_stored_embeddings = AsyncMock(
            side_effect=QdrantOperationError("qdrant down")
        )

        with pytest.raises(QdrantOperationError):
            await _first_run(qdrant, processed=[])

    @pytest.mark.asyncio
    async def test_unreadable_document_chunks_process_nothing(self) -> None:
        # Taking a failed read for "not indexed" would send it to the LLM.
        qdrant = FirstRunQdrant({}, point_count=3)
        qdrant.count_document_chunks = AsyncMock(
            side_effect=QdrantOperationError("timeout")
        )

        with pytest.raises(QdrantOperationError):
            await _first_run(qdrant, processed=[])

    @pytest.mark.asyncio
    async def test_stale_record_skips_documents_already_indexed(self) -> None:
        # An earlier run indexed A but could not save the record: A is seen
        # as changed again, and is recorded without the LLM.
        qdrant = FirstRunQdrant({"hash-a": 3}, point_count=3)

        indexer, detector, _ = await _first_run(
            qdrant, processed=[DOC_B], is_first_run=False
        )

        assert indexer._process_documents.await_args.args[0] == [DOC_B]
        paths = detector.mark_files_processed.await_args.args[0]
        assert paths == [DOC_A.cleaned_txt_path, DOC_B.cleaned_txt_path]


# ---------------------------------------------------------------------------
# RetryLimit
# ---------------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 11, 26, 17, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now


def _limit(tmp_path: Path, clock: Clock, data_hash: str = "hash-1") -> RetryLimit:
    return RetryLimit(
        state_file=tmp_path / "attempts.json",
        data_hash=data_hash,
        max_attempts=3,
        cooldown=timedelta(hours=24),
        clock=clock,
    )


class TestRetryLimit:
    def test_blocks_after_max_attempts_until_cooldown(self, tmp_path: Path) -> None:
        clock = Clock()
        limit = _limit(tmp_path, clock)

        for expected in (1, 2, 3):
            assert limit.blocked_until() is None
            assert limit.record_attempt() == expected
            clock.now += timedelta(hours=1)

        last_attempt = clock.now - timedelta(hours=1)
        assert limit.blocked_until() == last_attempt + timedelta(hours=24)

        clock.now = last_attempt + timedelta(hours=24)
        assert limit.blocked_until() is None  # one more run after the cooldown
        assert limit.record_attempt() == 4
        assert limit.blocked_until() == clock.now + timedelta(hours=24)

    def test_new_data_hash_starts_over(self, tmp_path: Path) -> None:
        clock = Clock()
        old = _limit(tmp_path, clock, "hash-1")
        for _ in range(3):
            old.record_attempt()

        new = _limit(tmp_path, clock, "hash-2")

        assert new.blocked_until() is None
        assert new.record_attempt() == 1
        assert old.blocked_until() is None  # only the latest hash is kept

    def test_clear_after_success(self, tmp_path: Path) -> None:
        clock = Clock()
        limit = _limit(tmp_path, clock)
        for _ in range(3):
            limit.record_attempt()

        limit.clear()

        assert limit.blocked_until() is None
        assert limit.record_attempt() == 1

    def test_a_run_stopped_by_the_budget_takes_its_count_back(
        self, tmp_path: Path
    ) -> None:
        clock = Clock()
        _limit(tmp_path, clock).record_attempt()
        _limit(tmp_path, clock).record_attempt()
        limit = _limit(tmp_path, clock)
        limit.uncount_this_run()  # not counted by this run: nothing to take back
        limit.record_attempt()

        limit.uncount_this_run()
        limit.uncount_this_run()  # only once

        assert _limit(tmp_path, clock).record_attempt() == 3

    def test_the_only_count_taken_back_leaves_no_record(self, tmp_path: Path) -> None:
        limit = _limit(tmp_path, Clock())
        limit.record_attempt()

        limit.uncount_this_run()

        assert not (tmp_path / "attempts.json").exists()

    def test_corrupt_record_starts_over(self, tmp_path: Path) -> None:
        clock = Clock()
        limit = _limit(tmp_path, clock)
        limit.state_file.write_text("{not json")

        assert limit.blocked_until() is None
        assert limit.record_attempt() == 1

    def test_unwritable_record_raises(self, tmp_path: Path) -> None:
        clock = Clock()
        blocker = tmp_path / "not-a-folder"
        blocker.write_text("")
        limit = RetryLimit(
            state_file=blocker / "attempts.json",
            data_hash="hash-1",
            max_attempts=3,
            cooldown=timedelta(hours=24),
            clock=clock,
        )

        with pytest.raises(OSError):
            limit.record_attempt()


class TestProcessDocumentsCountsAttempt:
    @pytest.mark.asyncio
    async def test_attempt_counted_before_documents_are_processed(
        self, tmp_path: Path
    ) -> None:
        indexer = object.__new__(main_indexer.VectorIndexer)
        indexer.config = SimpleNamespace(max_concurrent_documents=2)
        indexer.stats = ProcessingStats()
        indexer.error_logger = MagicMock()
        limit = _limit(tmp_path, Clock())
        indexer.retry_limit = limit
        seen: List[int] = []

        async def process_one(*_args: Any) -> tuple:
            seen.append(limit._read().attempts)  # type: ignore[union-attr]
            return (1, "content-hash", 0)

        indexer._process_single_document = process_one
        document = SimpleNamespace(document_hash="doc-a")

        await indexer._process_documents([document], MagicMock())

        assert seen == [1]

    @pytest.mark.asyncio
    async def test_no_documents_is_not_an_attempt(self, tmp_path: Path) -> None:
        indexer = object.__new__(main_indexer.VectorIndexer)
        indexer.config = SimpleNamespace(max_concurrent_documents=2)
        indexer.stats = ProcessingStats()
        indexer.error_logger = MagicMock()
        indexer.retry_limit = _limit(tmp_path, Clock())

        await indexer._process_documents([], MagicMock())

        assert not indexer.retry_limit.state_file.exists()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def _fake_indexer(**process_kwargs: Any) -> MagicMock:
    indexer = MagicMock()
    indexer.config = SimpleNamespace(
        active_connections_url="http://ruuter.test/active",
        environment="production",
        connection_id=None,
    )
    indexer.run_health_check = AsyncMock(return_value=True)
    indexer.process_all_documents = AsyncMock(**process_kwargs)
    indexer.cleanup = AsyncMock()
    indexer.api_client = SimpleNamespace(
        check_budget=AsyncMock(return_value="ok"), budget_exceeded=False
    )
    return indexer


async def _run_main(indexer: MagicMock, argv: List[str], state_file: Path) -> int:
    qdrant_manager = MagicMock()
    qdrant_manager.__aenter__ = AsyncMock(return_value=qdrant_manager)
    qdrant_manager.__aexit__ = AsyncMock(return_value=None)
    connection = main_indexer.IndexingConnection("production", "prod-uuid", "model")
    with (
        patch.object(main_indexer, "VectorIndexer", return_value=indexer),
        patch.object(
            main_indexer,
            "resolve_indexing_connection",
            AsyncMock(return_value=connection),
        ),
        patch.object(main_indexer, "QdrantManager", return_value=qdrant_manager),
        patch.object(main_indexer, "plan_reindex", AsyncMock(return_value=None)),
        patch.object(main_indexer, "_acquire_indexer_lock", return_value=MagicMock()),
        patch.object(main_indexer, "fcntl", MagicMock()),
        patch.object(main_indexer, "RETRY_STATE_FILE", state_file),
        patch("sys.argv", ["main_indexer.py", *argv]),
    ):
        return await main_indexer.main()


ARGV = ["--signed-url", "http://x/data.zip", "--data-hash", "hash-1"]


class TestMain:
    @pytest.mark.asyncio
    async def test_change_detection_failure_exits_5(self, tmp_path: Path) -> None:
        indexer = _fake_indexer(side_effect=DiffError("S3_FERRY_URL missing"))

        exit_code = await _run_main(indexer, ARGV, tmp_path / "attempts.json")

        assert exit_code == main_indexer.EXIT_CHANGE_DETECTION_FAILED == 5

    @pytest.mark.asyncio
    async def test_retry_limit_reached_exits_6_without_processing(
        self, tmp_path: Path
    ) -> None:
        state_file = tmp_path / "attempts.json"
        recent = datetime.now(timezone.utc).isoformat()
        state_file.write_text(
            f'{{"data_hash": "hash-1", "attempts": 3, "last_attempt_at": "{recent}"}}'
        )
        indexer = _fake_indexer(return_value=SimpleNamespace(documents_failed=0))

        exit_code = await _run_main(indexer, ARGV, state_file)

        assert exit_code == main_indexer.EXIT_RETRY_LIMIT_REACHED == 6
        indexer.process_all_documents.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_other_data_hash_is_not_blocked(self, tmp_path: Path) -> None:
        state_file = tmp_path / "attempts.json"
        recent = datetime.now(timezone.utc).isoformat()
        state_file.write_text(
            f'{{"data_hash": "hash-0", "attempts": 3, "last_attempt_at": "{recent}"}}'
        )
        indexer = _fake_indexer(return_value=SimpleNamespace(documents_failed=0))

        assert await _run_main(indexer, ARGV, state_file) == 0
        indexer.process_all_documents.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_success_clears_the_count(self, tmp_path: Path) -> None:
        state_file = tmp_path / "attempts.json"
        recent = datetime.now(timezone.utc).isoformat()
        state_file.write_text(
            f'{{"data_hash": "hash-1", "attempts": 2, "last_attempt_at": "{recent}"}}'
        )
        indexer = _fake_indexer(return_value=SimpleNamespace(documents_failed=0))

        assert await _run_main(indexer, ARGV, state_file) == 0
        assert not state_file.exists()

    @pytest.mark.asyncio
    async def test_partial_failure_keeps_the_count(self, tmp_path: Path) -> None:
        state_file = tmp_path / "attempts.json"
        recent = datetime.now(timezone.utc).isoformat()
        state_file.write_text(
            f'{{"data_hash": "hash-1", "attempts": 2, "last_attempt_at": "{recent}"}}'
        )
        indexer = _fake_indexer(return_value=SimpleNamespace(documents_failed=1))

        assert await _run_main(indexer, ARGV, state_file) == 2
        assert state_file.exists()

    @pytest.mark.asyncio
    async def test_retry_limit_given_to_the_indexer(self, tmp_path: Path) -> None:
        indexer = _fake_indexer(return_value=SimpleNamespace(documents_failed=0))

        await _run_main(indexer, ARGV, tmp_path / "attempts.json")

        assert isinstance(indexer.retry_limit, RetryLimit)
        assert indexer.retry_limit.data_hash == "hash-1"

    @pytest.mark.asyncio
    async def test_without_data_hash_runs_unlimited(self, tmp_path: Path) -> None:
        indexer = _fake_indexer(return_value=SimpleNamespace(documents_failed=0))

        exit_code = await _run_main(
            indexer, ["--signed-url", "http://x/data.zip"], tmp_path / "a.json"
        )

        assert exit_code == 0
        assert indexer.retry_limit is None


class TestBudget:
    """The indexing connection's budget stops indexing like it stops chat."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("state", ["over_budget", "inactive", "unknown"])
    async def test_connection_that_cannot_spend_is_not_indexed(
        self, tmp_path: Path, state: str
    ) -> None:
        state_file = tmp_path / "attempts.json"
        indexer = _fake_indexer(return_value=SimpleNamespace(documents_failed=0))
        indexer.api_client.check_budget = AsyncMock(return_value=state)

        exit_code = await _run_main(indexer, ARGV, state_file)

        assert exit_code == main_indexer.EXIT_BUDGET_EXCEEDED == 7
        indexer.process_all_documents.assert_not_awaited()
        assert not state_file.exists()  # no attempt counted: nothing was spent

    @pytest.mark.asyncio
    async def test_budget_running_out_during_the_run_exits_7(
        self, tmp_path: Path
    ) -> None:
        state_file = tmp_path / "attempts.json"
        recent = datetime.now(timezone.utc).isoformat()
        state_file.write_text(
            f'{{"data_hash": "hash-1", "attempts": 1, "last_attempt_at": "{recent}"}}'
        )
        indexer = _fake_indexer()

        async def process_all_documents(reindex: Any) -> Any:
            assert indexer.retry_limit.record_attempt() == 2
            indexer.api_client.budget_exceeded = True  # a call answered 402
            return SimpleNamespace(documents_failed=3)

        indexer.process_all_documents = process_all_documents

        assert await _run_main(indexer, ARGV, state_file) == 7
        # This run's count is taken back; the earlier failed run still counts.
        assert '"attempts": 1' in state_file.read_text()

    @pytest.mark.asyncio
    async def test_402_on_the_test_embedding_is_not_waited_out(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from vector_indexer.api_client import BudgetExceededError

        monkeypatch.setattr(main_indexer, "REINDEX_EMBEDDING_READY_DELAY_SECONDS", 0)
        indexer = _bare_indexer()
        indexer.api_client = SimpleNamespace(
            create_embeddings_batch=AsyncMock(
                side_effect=BudgetExceededError("over budget")
            )
        )

        # Not a RuntimeError ("no working embedding"), which would exit 1.
        with pytest.raises(BudgetExceededError):
            await indexer._wait_for_test_embedding("contextual_chunks_azure", 3072)
        indexer.api_client.create_embeddings_batch.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_documents_queued_after_a_402_are_not_started(self) -> None:
        indexer = _bare_indexer()
        del indexer._process_documents  # the real one
        indexer.api_client = SimpleNamespace(budget_exceeded=True)
        indexer.retry_limit = None

        processed, _ = await indexer._process_documents([DOC_A, DOC_B], MagicMock())

        assert processed == []
        assert indexer.stats.documents_failed == 2
        indexer.document_loader.load_document.assert_not_called()
        # Counted once in the summary, not logged as a failure per document.
        indexer.error_logger.log_document_failure.assert_not_called()

    @pytest.mark.asyncio
    async def test_budget_refused_before_any_document_exits_7(
        self, tmp_path: Path
    ) -> None:
        from vector_indexer.api_client import BudgetExceededError

        indexer = _fake_indexer(side_effect=BudgetExceededError("over budget"))

        assert await _run_main(indexer, ARGV, tmp_path / "attempts.json") == 7

"""Main diff detector for identifying changed files."""

import os
from pathlib import Path
from typing import List, Optional, Dict, Any
from loki_logger import LokiLogger
import hashlib

from constants import DiffIdentifierConstants
from dataset_download import DATASETS_PATH
from diff_identifier.diff_models import DiffConfig, DiffError, DiffResult
from diff_identifier.version_manager import VersionManager
from dotenv import load_dotenv
from src.constants_loader import get_constant

# Only DVC's optional S3 settings are read from the environment.
load_dotenv(".env")

# Initialize Loki logger
logger = LokiLogger(service_name="diff-detector")


class DiffDetector:
    """Main orchestrator for diff identification."""

    def __init__(self, config: DiffConfig) -> None:
        self.config = config
        self.version_manager = VersionManager(config)

    async def get_changed_files(self) -> DiffResult:
        """
        Get list of files that need processing.

        Returns:
            DiffResult with files to process and metadata

        Raises:
            DiffError: If the changes cannot be determined. There is no
                fallback to processing every file: re-indexing the whole
                knowledge base sends every chunk to the LLM, so a broken change
                detection must stop the run instead (see the incident of
                26-27 November 2026).
        """
        try:
            logger.info("Starting diff identification process...")

            # First, check for existing processed files metadata (this is the source of truth)
            logger.info("Checking for existing processed files metadata...")
            processed_state = await self.version_manager.get_processed_files_metadata()

            # DVC only backs up the dataset; change detection does not use it.
            await self._ensure_dvc_initialized()

            # Scan current files
            logger.info("Scanning current dataset files...")
            current_files = self.version_manager.scan_current_files()

            if not current_files:
                logger.info("No files found in datasets directory")
                return DiffResult(
                    new_files=[],
                    total_files_scanned=0,
                    previously_processed_count=0
                    if processed_state is None
                    else processed_state.total_processed,
                    is_first_run=processed_state is None,
                )

            # Determine if this is truly a first run based on metadata existence
            if processed_state is None:
                logger.info("No previous metadata found - this is a first run")
                return DiffResult(
                    new_files=list(current_files.values()),
                    total_files_scanned=len(current_files),
                    previously_processed_count=0,
                    is_first_run=True,
                )

            # This is an incremental run - identify all types of changes
            logger.info(
                f"Previous metadata found with {processed_state.total_processed} processed files"
            )
            changes = self.version_manager.identify_comprehensive_changes(
                current_files, processed_state
            )

            result = DiffResult(
                new_files=changes["new_files"],
                modified_files=changes["modified_files"],
                deleted_files=changes["deleted_files"],
                unchanged_files=changes["unchanged_files"],
                total_files_scanned=len(current_files),
                previously_processed_count=processed_state.total_processed,
                is_first_run=False,
                chunks_to_delete=changes["chunks_to_delete"],
                estimated_cleanup_count=changes["estimated_cleanup_count"],
            )

            logger.info(
                f"Diff identification complete: {len(result.new_files)} files need processing"
            )
            return result

        except DiffError:
            raise
        except Exception as e:
            raise DiffError(f"Diff identification failed: {e}", e) from e

    async def _ensure_dvc_initialized(self) -> None:
        """Initialize DVC when it is configured and not yet initialized.

        DVC is a backup of the dataset in S3, not part of change detection, so
        a missing configuration or a failed initialization is only logged.
        """
        if not self.config.dvc_enabled or self.version_manager.is_dvc_initialized():
            return
        logger.info("DVC not initialized - initializing now")
        try:
            await self.version_manager.initialize_dvc()
        except DiffError as e:
            logger.warning(f"DVC initialization failed - dataset backup skipped: {e}")

    async def mark_files_processed(
        self,
        processed_file_paths: List[str],
        force_metadata_update: bool = False,
        chunks_info: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        """
        Mark files as successfully processed and update metadata.

        Args:
            processed_file_paths: List of file paths that were processed successfully
            force_metadata_update: Force metadata update even if no new files processed (for cleanup operations)
            chunks_info: Optional dict mapping document_hash to {"chunk_count": int}

        Raises:
            DiffError: If marking files fails
        """
        try:
            # Handle cleanup-only scenarios (no new files processed)
            if not processed_file_paths and force_metadata_update:
                logger.info(
                    "Updating metadata for cleanup operations (no new files processed)..."
                )
                await self.version_manager.update_processed_files_metadata({})
                logger.info("Metadata updated for cleanup operations")
                return

            if not processed_file_paths:
                logger.info("No files to mark as processed")
                return

            logger.info(f"Marking {len(processed_file_paths)} files as processed...")

            # Log chunks_info summary only (avoid massive logs)
            if chunks_info:
                total_chunks = sum(
                    info.get("chunk_count", 0) for info in chunks_info.values()
                )
                logger.info(
                    f"RECEIVED CHUNKS INFO: {len(chunks_info)} documents, {total_chunks} total chunks"
                )
            else:
                logger.warning("No chunks_info provided to mark_files_processed")

                # Calculate hashes for processed files
            processed_files: Dict[str, str] = {}
            for file_path in processed_file_paths:
                try:
                    full_path = Path(file_path)
                    if full_path.exists():
                        # IMPORTANT: Read file exactly the same way as document_loader.py
                        with open(full_path, "r", encoding="utf-8") as f:
                            content = f.read().strip()  # Match document_loader exactly

                        file_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
                        processed_files[file_hash] = file_path
                        logger.debug(
                            f"PROCESSED FILE: {file_path} -> {file_hash[:12]}..."
                        )

                        # Debug: Check if this file_hash exists in chunks_info
                        if chunks_info and file_hash in chunks_info:
                            chunk_count = chunks_info[file_hash].get("chunk_count", 0)
                            logger.info(
                                f"MATCHED CHUNK INFO: {file_hash[:12]}... has {chunk_count} chunks"
                            )
                        elif chunks_info:
                            logger.warning(
                                f"NO MATCH: {file_hash[:12]}... not found in chunks_info"
                            )
                            logger.info(
                                f"   Available chunks_info keys: {[k[:12] + '...' for k in chunks_info.keys()]}"
                            )

                    else:
                        logger.warning(f"Processed file not found: {file_path}")
                except Exception as e:
                    logger.warning(f"Failed to hash processed file {file_path}: {e}")

            if not processed_files:
                logger.warning("No valid processed files to record")
                return

            # Update metadata
            await self.version_manager.update_processed_files_metadata(
                processed_files, chunks_info
            )

            # Back up the dataset with DVC. The metadata is already stored, so a
            # failed backup must not report the files as unprocessed.
            if self.config.dvc_enabled and self.version_manager.is_dvc_initialized():
                try:
                    await self.version_manager.commit_dvc_changes()
                except DiffError as e:
                    logger.warning(f"DVC backup of the dataset failed: {e}")

            logger.info(
                f"Successfully marked {len(processed_files)} files as processed"
            )

        except Exception as e:
            raise DiffError(f"Failed to mark files as processed: {str(e)}", e) from e

    async def _handle_first_run(self) -> DiffResult:
        """
        Handle first run setup.

        Returns:
            DiffResult for first run

        Raises:
            DiffError: If first run setup fails
        """
        try:
            logger.info("Setting up DVC for first run...")

            # Initialize DVC
            await self.version_manager.initialize_dvc()

            # Get all files for processing
            current_files = self.version_manager.scan_current_files()

            logger.info(
                f"First run setup complete: {len(current_files)} files to process"
            )

            return DiffResult(
                new_files=list(current_files.values()),
                total_files_scanned=len(current_files),
                previously_processed_count=0,
                is_first_run=True,
            )

        except Exception as e:
            raise DiffError(f"First run setup failed: {str(e)}", e) from e


def create_diff_config() -> DiffConfig:
    """
    Create DiffConfig.

    - S3Ferry keeps the processed-files record, so change detection needs it.
      Its URL is read from constants.ini: CronManager runs job scripts with an
      empty environment, so environment variables never reach the indexer
      (a missing S3_FERRY_URL caused the incident of 26-27 November 2026).
    - The datasets folder is the one the dataset is extracted to.
    - DVC, a backup of the dataset in S3, is optional: it is used only when
      every one of its S3 settings is in the environment.

    Returns:
        DiffConfig instance

    Raises:
        DiffError: If S3_FERRY_URL is missing from constants.ini
    """
    try:
        s3_ferry_url = get_constant("S3_FERRY_URL")
    except RuntimeError as e:
        raise DiffError(f"Change detection is not configured: {e}", e) from e

    try:
        dvc_settings = {
            name: os.getenv(name)
            for name in (
                "S3_DATA_BUCKET_NAME",
                "S3_DATA_BUCKET_PATH",
                "S3_ENDPOINT_URL",
                "S3_ACCESS_KEY_ID",
                "S3_SECRET_ACCESS_KEY",
            )
        }
        missing = [name for name, value in dvc_settings.items() if not value]
        if missing:
            logger.warning(
                f"DVC dataset backup disabled - not set: {', '.join(missing)}"
            )
            dvc_remote_url = None
        else:
            dvc_remote_url = (
                f"s3://{dvc_settings['S3_DATA_BUCKET_NAME']}/"
                f"{dvc_settings['S3_DATA_BUCKET_PATH']}/datasets/dvc-cache"
            )

        # S3Ferry is already configured with bucket context, so no need for s3_bucket_path prefix
        metadata_filename = DiffIdentifierConstants.METADATA_FILENAME
        config = DiffConfig(
            s3_ferry_url=s3_ferry_url,
            metadata_s3_path=f"datasets/{metadata_filename}",
            datasets_path=str(DATASETS_PATH),
            metadata_filename=metadata_filename,
            dvc_remote_url=dvc_remote_url,
            s3_endpoint_url=dvc_settings["S3_ENDPOINT_URL"],
            s3_access_key_id=dvc_settings["S3_ACCESS_KEY_ID"],
            s3_secret_access_key=dvc_settings["S3_SECRET_ACCESS_KEY"],
        )

        logger.info("Diff configuration loaded successfully")
        logger.info(f"S3Ferry URL: {config.s3_ferry_url}")
        logger.info(f"Metadata S3 Path: {config.metadata_s3_path}")
        logger.info(f"DVC Remote URL: {config.dvc_remote_url}")
        logger.info(f"Datasets Path: {config.datasets_path}")

        return config

    except Exception as e:
        raise DiffError(f"Failed to create diff configuration: {str(e)}", e) from e

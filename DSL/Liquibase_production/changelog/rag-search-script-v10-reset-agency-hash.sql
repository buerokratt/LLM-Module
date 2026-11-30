-- liquibase formatted sql

-- changeset reset-agency-hash:rag-script-v10-changeset1 splitStatements:false
-- Issue #805: before the fix, the data/update sync stored the CKB data hash
-- BEFORE the vector indexer ran. When that run failed (e.g. no production LLM
-- connection), the hash stayed stored with an empty knowledge base, and every
-- later sync answered "No sync required". Clearing the hash once makes the next
-- hourly sync run the indexer again.
-- Safe for healthy environments: the indexer's diff detector skips files that
-- were already indexed, so nothing is re-embedded and no LLM calls are made.
--
-- Order-independent on purpose: Liquibase_production/changelog.yaml uses
-- includeAll, which runs files alphabetically, so this "v10" file runs right
-- after v1 - before v7 moves agency_sync from public to rag_search. The table
-- is therefore reset in whichever schema it is in, and a database without it
-- yet is left alone (a new table starts with no hash).
DO $$
BEGIN
    IF to_regclass('rag_search.agency_sync') IS NOT NULL THEN
        UPDATE rag_search.agency_sync SET agency_data_hash = NULL;
    ELSIF to_regclass('public.agency_sync') IS NOT NULL THEN
        UPDATE public.agency_sync SET agency_data_hash = NULL;
    END IF;
END $$;
-- rollback SELECT 1;

-- The active production and testing connection (the newest per environment,
-- as get-production-connection / get-testing-connection pick them), read in
-- one statement so a production swap is never seen half done.
-- Only the columns the services need (served by the service-to-service route
-- Ruuter.private internal/llm-connections/active), so budgets and other
-- settings stay out of it.
SELECT DISTINCT ON (environment)
    id,
    vault_uuid,
    connection_name,
    environment,
    embedding_platform,
    embedding_model
FROM rag_search.llm_connections
WHERE environment IN ('production', 'testing')
    AND connection_status = 'active'
ORDER BY environment, created_at DESC;

-- liquibase formatted sql

-- changeset remove-outdated-models:rag-script-v9.1-changeset1
-- Remove retired and deprecated models from the selectable model catalogue.
-- Existing llm_connections rows store the model as text and are not affected.
DELETE FROM rag_search.llm_models
WHERE (platform_id = (SELECT id FROM rag_search.llm_platforms WHERE platform_key = 'azure')
       AND model_key IN ('gpt-4o', 'gpt-4o-mini', 'gpt-4.1'))
   OR (platform_id = (SELECT id FROM rag_search.llm_platforms WHERE platform_key = 'aws')
       AND model_key IN ('anthropic-claude-3.5-sonnet', 'anthropic-claude-3.7-sonnet'));
-- rollback INSERT INTO rag_search.llm_models (platform_id, model_key, model_name) VALUES ((SELECT id FROM rag_search.llm_platforms WHERE platform_key = 'azure'), 'gpt-4o-mini', 'GPT-4o-mini'), ((SELECT id FROM rag_search.llm_platforms WHERE platform_key = 'azure'), 'gpt-4o', 'GPT-4o'), ((SELECT id FROM rag_search.llm_platforms WHERE platform_key = 'azure'), 'gpt-4.1', 'GPT-4.1'), ((SELECT id FROM rag_search.llm_platforms WHERE platform_key = 'aws'), 'anthropic-claude-3.5-sonnet', 'Anthropic Claude 3.5 Sonnet'), ((SELECT id FROM rag_search.llm_platforms WHERE platform_key = 'aws'), 'anthropic-claude-3.7-sonnet', 'Anthropic Claude 3.7 Sonnet') ON CONFLICT (platform_id, model_key) DO NOTHING;

SELECT u.login,
       u.first_name,
       u.last_name,
       u.id_code,
       u.display_name,
       u.csa_title,
       u.csa_email,
       ua.authority_name AS authorities
FROM rag_search."user" u
         LEFT JOIN (SELECT authority_name, user_id
                    FROM rag_search.user_authority AS ua
                    WHERE ua.id IN (SELECT max(id)
                                    FROM rag_search.user_authority
                                    GROUP BY user_id)) ua ON u.id_code = ua.user_id
WHERE u.status <> 'deleted'
  AND u.id_code = :userIdCode
  AND array_length(ua.authority_name, 1) > 0
  AND u.id IN (SELECT max(id) FROM rag_search."user" GROUP BY id_code);

-- Full-text ranking. $1 = plain query, $2 = part prefix or NULL,
-- $3 = exact section_code or NULL, $4 = limit.
SELECT id, ord, section_code, section_title, path, page, text,
       ts_rank_cd(tsv, plainto_tsquery('english', $1)) AS score
FROM chunks
WHERE tsv @@ plainto_tsquery('english', $1)
  AND ($2::text IS NULL OR section_code LIKE $2 || '.%')
  AND ($3::text IS NULL OR section_code = $3)
ORDER BY score DESC
LIMIT $4;

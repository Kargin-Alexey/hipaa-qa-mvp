-- Cosine similarity over halfvec. Filters are optional:
-- $2 = part prefix (e.g. '160'), $3 = exact section_code (e.g. '164.502').
-- Pass NULL to skip a filter.
SELECT id, ord, section_code, section_title, path, page, text,
       1 - (embedding <=> $1::halfvec) AS score
FROM chunks
WHERE embedding IS NOT NULL
  AND ($2::text IS NULL OR section_code LIKE $2 || '.%')
  AND ($3::text IS NULL OR section_code = $3)
ORDER BY embedding <=> $1::halfvec
LIMIT $4;

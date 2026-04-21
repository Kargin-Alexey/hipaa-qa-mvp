-- Fetch chunks by an array of ord values (used for neighbor expansion).
SELECT id, ord, section_code, section_title, path, page, text
FROM chunks
WHERE ord = ANY($1::int[])
ORDER BY ord ASC;

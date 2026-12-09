# Portfolio reliability review — 9 December 2026

## Changes
- Restore the missing `app.parsing.ast_parser` module with a non-executing Python AST parser and the metadata contract consumed by graph building and chunking.
- Preserve decorated/async function locations, signatures, imports, class methods and syntactic calls. Unsupported languages and parse errors fail explicitly.
- Verify GitHub webhook HMAC over original request bytes; disable webhook dispatch when no secret is configured. Validate repository UUIDs at the HTTP boundary.
- Keep partial graph/embedding work out of complete coverage and count unchanged successfully indexed files.
- Align database and embedding-service hash keys so unchanged chunks do not incur repeated embedding calls.
- Fix generic “what does” wording overriding dependency intent.
- Add offline regression CI and correct the README implementation status.

## Validation
Fresh Python 3.12 environment using `backend/requirements-test.txt`:
`python -m pytest tests -q` from `backend` — **62 passed**.
Services are mocked; this is not a full ingestion-to-query deployment test.
The original production requirements attempted to build an old `blis` dependency
and failed in this Python 3.12 environment. The isolated test manifest is verified;
the production dependency stack still needs a compatible clean-install review.

## Portfolio wording and remaining work
“Built a Python code indexing prototype with AST metadata, graph and vector
retrieval components, asynchronous ingestion and a React interface.”
The new parser uses Python's standard library, not Tree-sitter. Multi-language
parsing, nested symbol resolution, reliable cross-file call resolution and
end-to-end service validation remain work. Do not claim large-repository API
flow tracing has been benchmarked. Authentication, repository isolation and
production secret configuration also need review before public deployment.

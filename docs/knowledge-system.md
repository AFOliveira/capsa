# Capsa Knowledge System

Capsa is a small retrieval engine, not a chat model. It stores documents, embeds chunks, and returns the most relevant chunks for a query.

## Core Model

```text
source data -> queue -> chunk -> embedding server -> libSQL vector DB -> semantic search -> CLI/MCP
```

- A vector DB stores numeric embeddings plus document metadata.
- Semantic search embeds the query and finds nearby document chunk vectors.
- Tags and categories live in metadata. They organize and filter operational views; they do not change vector similarity.
- One embedding model should be used per DB. Changing models means rebuilding the DB.

## Embedding Server

Capsa expects an OpenAI-compatible embeddings endpoint.

Local CPU example:

```bash
docker run -p 9000:80 ghcr.io/huggingface/text-embeddings-inference:cpu-latest \
  --model-id nomic-ai/nomic-embed-text-v1.5
```

Then use:

```bash
capsa --base-url http://localhost:9000/v1 \
  --model nomic-ai/nomic-embed-text-v1.5 \
  --db-path knowledge.db \
  serve --rw
```

An embedding server turns text into vectors. Capsa stores those vectors; semantic search compares query vectors against stored chunk vectors.

## Ingest Types

File formats:

```bash
capsa --db-path knowledge.db txt notes.md --tag project-x --category notes --allow afonso
capsa --db-path knowledge.db pdf paper.pdf --tag research --access company
capsa --db-path knowledge.db pptx deck.pptx --category slides
capsa --db-path knowledge.db xls data.xlsx --category spreadsheet
capsa --db-path knowledge.db yt VIDEO_ID --tag video
```

Code:

```bash
capsa --db-path knowledge.db code ./src --tag code --category backend --allow afonso@nekko.ai
```

Code ingestion stores one code file per document. Metadata includes path, language, source/source_type, tags, category, and optional `allowed_people`. The indexed text includes a small file/language header plus the raw code. Semantic search works over identifiers, comments, strings, and nearby implementation context.

URL:

```bash
capsa --db-path knowledge.db url https://example.com/page --tag web --access public
```

URL ingestion fetches HTTP/HTTPS only, follows limited redirects, strips simple HTML tags, and enforces the normal ingest size cap after fetch. Do not use it as an MCP tool unless you also add SSRF controls.

Meeting transcript:

```bash
capsa --db-path knowledge.db meeting ./meeting.txt \
  --title "Design review" \
  --date 2026-07-01 \
  --participant alice@nekko.ai \
  --participant bob@nekko.ai \
  --tag meeting \
  --access company \
  --allow alice \
  --allow bob
```

Capsa does not record audio. Use a recorder/transcriber first, then ingest the transcript.

## Manage The DB

List documents:

```bash
capsa --db-path knowledge.db list --limit 50
```

List tags and categories:

```bash
capsa --db-path knowledge.db tags
```

Set category or add tags:

```bash
capsa --db-path knowledge.db categorize 42 --category api --tag rust --tag mcp --allow afonso
```

Replace metadata:

```bash
capsa --db-path knowledge.db update-metadata 42 metadata.json
```

Delete a document and its embedding rows:

```bash
capsa --db-path knowledge.db delete 42
```

Metadata-only updates do not re-embed content. Deleting uses the existing foreign-key cascade from documents to embeddings.

## MCP

Read-only server behind a Google/OIDC auth proxy:

```bash
capsa --db-path knowledge.db serve \
  --trusted-auth-header X-Auth-Request-Email \
  --bind 127.0.0.1:10080
```

Read-write server behind a Google/OIDC auth proxy:

```bash
CAPSA_WRITE_TOKEN="$(openssl rand -hex 32)" \
capsa --db-path knowledge.db serve --rw \
  --trusted-auth-header X-Auth-Request-Email \
  --write-token-env CAPSA_WRITE_TOKEN \
  --bind 127.0.0.1:10080
```

Capsa defaults to `--allowed-email-domain nekko.ai` for MCP serving. In this
mode an upstream proxy such as oauth2-proxy verifies Google login with
`openid email profile`, enforces the Google Workspace domain, and injects the
verified email header. Capsa never receives OAuth access tokens or refresh
tokens, and MCP tool payloads do not need to include an email.

Unsafe local/dev mode, only when no auth proxy is present:

```bash
capsa --db-path knowledge.db serve --trust-tool-actor-email
```

Metadata-only MCP:

```bash
capsa --db-path knowledge.db serve \
  --trusted-auth-header X-Auth-Request-Email \
  --metadata-only
```

MCP tools:

- Read-only: `search`, `fetch_document`, `list_documents`, `list_tags`.
- Read-write: adds `ingest`, `update_metadata`, `delete_document`.

MCP privacy policy:

- MCP serving defaults to Nekko-only access with `--allowed-email-domain nekko.ai`.
- `access: "public"` is visible to authenticated Nekko users, not the open internet.
- `access: "company"` is also visible to authenticated Nekko users.
- `access: "private"` is hidden unless `allowed_people` lists the caller.
- Unknown `access` values are hidden.
- `allowed_people`, `allowed_users`, or `owners` metadata narrows access to specific people.
- CLI `--allow afonso` stores `afonso@nekko.ai`; full emails are also accepted.
- `--trusted-auth-header` makes that email come from a trusted HTTP header set by an auth proxy.
- Tool-supplied `actor_email` is ignored by default. `--trust-tool-actor-email` exists only for unsafe local/dev testing.
- Write tools also require `write_token` when `--write-token-env` is configured.
- `--metadata-only` hides matched chunks and full content from MCP responses.

Keep MCP bound to localhost unless you put it behind TLS and real authentication. Only trust `--trusted-auth-header` when clients cannot bypass the auth proxy and set that header themselves.

## Google Publish

`gcloud pubsub topics publish` publishes a message to Pub/Sub. It does not publish Capsa.

Node packages publish to Google Artifact Registry with `gcloud artifacts print-settings npm` plus `npm publish`.

Capsa is Rust. The normal public publishing path is:

```bash
cargo publish
```

## Nekko/Ainekko

The public `aifoundry-org/ainekko` repo is not a Capsa-like knowledge MCP server.

`nekko-labs/nekko-mcp` is an MCP runtime/gateway for stdio MCP servers. Current Capsa serves streamable HTTP MCP, so direct supervision needs one of:

- a small HTTP-to-stdio bridge,
- stdio transport in Capsa,
- streamable HTTP downstream support in NekkoMCP.

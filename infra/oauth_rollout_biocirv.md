# BioCirV MCP Google OAuth 2.1 Rollout Runbook

> **Deployment scope**: BioCirV-specific (`biocirv-470318`). Not intended for upstreaming to `sci-rag-kit`.
> **No secrets are stored in git.** Real collaborator emails, OAuth client secrets, and JWT signing keys live exclusively in Google Cloud Secret Manager.

---

## 1. Credential & Downstream Resource Inventory (Review Before Deploy)

### New Credentials / Secrets Introduced
| Secret Name (Secret Manager) | Env Var on Cloud Run | Purpose | Rotation Notes |
| --- | --- | --- | --- |
| `biocirv-oauth-client-secret` | `SCI_RAG_OAUTH_CLIENT_SECRET` | Google OAuth 2.0 Web Client secret | Rotate in GCP Console -> Credentials, then add a new Secret Manager version. |
| `biocirv-oauth-jwt-keys` | `SCI_RAG_OAUTH_JWT_KEYS` | JSON map `{"k1": "<48-byte random>"}` for HS256 JWT access tokens (minimum 32 bytes; first key signs, all keys verify) | Zero-downtime rotation: prepend `"k2"` as first key in JSON, roll revision, remove `"k1"` after access-token TTL (30 min). |
| `biocirv-oauth-policy` | `SCI_RAG_OAUTH_POLICY` | Real JSON access policy (`@lbl.gov` + real collaborator allowlist; template in `infra/oauth_policy.biocirv.example.json`) | Update Secret Manager version and roll revision; policy is re-evaluated on every refresh token exchange (access tokens expire in 30 min). |

### Non-Secret Cloud Run Environment Variables
- `SCI_RAG_OAUTH_ISSUER_URL=https://sci-rag-xy45yfiqaq-uc.a.run.app`
- `SCI_RAG_OAUTH_RESOURCE_URL=https://sci-rag-xy45yfiqaq-uc.a.run.app/mcp`
- `SCI_RAG_OAUTH_PROVIDER=google`
- `SCI_RAG_OAUTH_CLIENT_ID=<your-web-client-id>.apps.googleusercontent.com`
- `SCI_RAG_OAUTH_ALLOWED_REDIRECT_URIS=` *(explicitly empty string = loopback-only default for Claude Code / Antigravity / local clients)*

### Downstream Resources Impacted
- **Streamlit Demo App (`BIOCIRV_API_KEY`)**: Unaffected; `SCI_RAG_API_KEYS` **must remain mounted** on Cloud Run so `CompositeAuthBackend` keeps `StaticKeyBackend` and `X-API-Key` precedence active on both `/v1/*` and `/mcp`.
- **Cloud Run IAM Edge (`allUsers` Invoker Required)**: The OAuth-enabled Cloud Run service must allow unauthenticated HTTP invocation (`--allow-unauthenticated` / `roles/run.invoker` for `allUsers`). If Cloud Run IAM edge authentication is required, Google's edge proxy rejects `Authorization: Bearer <sci-rag JWT>` before it reaches the container, and standard MCP clients cannot send `X-API-Key`. Application-level auth (`CompositeAuthBackend`) enforces fail-closed access on every route, and startup refuses to run `OpenBackend` if any `visibility="internal"` document exists.
- **Cloud Run Scaling (`min-instances` & `max-instances`)**: Scale-to-zero (`min-instances=0`) is safe because all OAuth state lives in Cloud SQL Postgres with bounded batch TTL pruning. Set a concrete small `--max-instances` cap (e.g., `3`–`5`, via `var.max_instances` in Terraform) on the public `allUsers` service: DCR and per-caller rate limits are in-memory per instance, so the effective ceiling scales with instance count. Updating `biocirv-oauth-policy` or `biocirv-oauth-jwt-keys` in Secret Manager requires rolling a new Cloud Run revision.
- **Cloud SQL (`biocirv-kb`)**: Requires running Alembic migrations `0008_document_visibility` and `0009_oauth_state` using the **new** container image before shifting traffic to the new Cloud Run revision. Both migrations are additive and backward-compatible with the prior revision. Note that `0008_document_visibility` defaults all pre-existing documents to `visibility='external'`; re-ingest any internal documents with `visibility: internal` in the manifest before onboarding external OAuth users.
- **Terraform Ownership (`infra/terraform/main.tf`)**: `google_cloud_run_v2_service.api`, `google_cloud_run_v2_job.ops`, `max_instance_count`, and the `allUsers` IAM binding (`var.allow_unauthenticated`) are Terraform-managed. Do not mix imperative `gcloud run services update` flags with future `terraform apply` runs without updating Terraform to match, or the next `terraform apply` will revert OAuth env vars, secret mounts, `max_instances`, and `allUsers` (stripping a subset of `SCI_RAG_OAUTH_*` variables will fail startup closed).
- **Google Cloud OAuth Consent Screen (`biocirv-470318`)**: Must register `https://sci-rag-xy45yfiqaq-uc.a.run.app/oauth/callback` as an Authorized Redirect URI, request only `openid email` scopes (non-sensitive), and be published as **External -> In Production** (leaving the consent screen in "Testing" restricts sign-in to manually listed test users and expires refresh tokens after 7 days).

---

## 2. Rollout Sequence (After All PRs Are Reviewed & Merged)

1. **Record Streamlit baseline**: Confirm the current Streamlit app can query `https://sci-rag-xy45yfiqaq-uc.a.run.app/v1/status` before making changes.
2. **Create Google OAuth 2.0 Web Application Client** in GCP project `biocirv-470318`:
   - Authorized redirect URI: `https://sci-rag-xy45yfiqaq-uc.a.run.app/oauth/callback`
   - Consent screen: **External** (published to Production, requesting only `openid` and `email`).
3. **Create the three Secret Manager secrets** (operator generates the JWT signing key locally with `openssl rand -base64 48`):
   ```bash
   # Example secret creation (run locally; never commit secret values)
   JWT_KEY="$(openssl rand -base64 48)"
   printf '{"k1":"%s"}' "$JWT_KEY" | gcloud secrets create biocirv-oauth-jwt-keys --data-file=-
   printf '%s' "$OAUTH_CLIENT_SECRET" | gcloud secrets create biocirv-oauth-client-secret --data-file=-
   gcloud secrets create biocirv-oauth-policy --data-file=/path/to/local_policy.json
   ```
   Grant `roles/secretmanager.secretAccessor` on all three secrets to the `sci-rag` Cloud Run runtime service account, and keep `SCI_RAG_API_KEYS` mounted.
4. **Build/push the new image and run DB migrations BEFORE serving traffic on it**:
   - Update `sci-rag-ops` to the **new** image first (running the old `sci-rag-ops` image reports already at head and skips `0008`/`0009`):
     ```bash
     gcloud run jobs update sci-rag-ops --region us-central1 --image <NEW_IMAGE>
     gcloud run jobs execute sci-rag-ops --region us-central1 --wait
     ```
   - Confirm Cloud SQL Alembic head is `0009` (via `sci-rag doctor` or `SELECT version_num FROM alembic_version;`).
   - If the corpus contains internal documents, re-ingest them with `visibility: internal` in the manifest now (migration `0008` defaults all existing rows to `visibility='external'`).
5. **Deploy the updated Cloud Run revision via Terraform** (preferred so state stays in sync):
   - Add the `SCI_RAG_OAUTH_*` env vars and three Secret Manager mounts to `infra/terraform/main.tf` (keeping `SCI_RAG_API_KEYS` mounted), and apply with `-var image=<NEW_IMAGE> -var allow_unauthenticated=true -var max_instances=3` (or your chosen cap).
   - *(Alternative if not using Terraform for this service)*: deploy imperatively with `gcloud run services update` (`--allow-unauthenticated`, `--max-instances=3`, new env vars and secret mounts, retaining the prior revision) and do not run `terraform apply` again until `main.tf` is updated to match.

### Rollback Procedure
- Route traffic back to the retained previous revision immediately:
  ```bash
  gcloud run services update-traffic sci-rag --region us-central1 --to-revisions <PREVIOUS_REVISION>=100
  ```
  Note: pinning traffic with `--to-revisions` disables automatic routing to subsequent deploys until you run `gcloud run services update-traffic sci-rag --region us-central1 --to-latest`. Also note that traffic rollback does not remove the service-level `allUsers` IAM binding; run `gcloud run services remove-iam-policy-binding sci-rag --region us-central1 --member=allUsers --role=roles/run.invoker` if you want to restore Cloud Run IAM edge auth.
- Or, to disable OAuth on a new revision while keeping Streamlit working: remove **all** `SCI_RAG_OAUTH_*` env vars and secret mounts (leaving `SCI_RAG_API_KEYS` intact). Removing only a subset of `SCI_RAG_OAUTH_*` variables intentionally fails startup closed.
- Database migrations `0008` and `0009` are additive and backward-compatible with prior revisions; no destructive downgrade is needed during rollback.

---

## 3. Post-Deploy Verification Checklist

1. **Secrets & migration check**:
   - Confirm all three OAuth secrets plus `SCI_RAG_API_KEYS` are mounted on the active revision.
   - Confirm Cloud SQL Alembic head is `0009`.
2. **Discovery check**:
   - `curl -sS https://sci-rag-xy45yfiqaq-uc.a.run.app/.well-known/oauth-protected-resource/mcp`
   - `curl -sS https://sci-rag-xy45yfiqaq-uc.a.run.app/.well-known/oauth-authorization-server`
3. **Unauthenticated `/mcp` challenge**:
   - Confirm `401` with `WWW-Authenticate: Bearer resource_metadata="https://sci-rag-xy45yfiqaq-uc.a.run.app/.well-known/oauth-protected-resource/mcp"`.
4. **Live client E2E (Claude Code / Antigravity)**:
   - `@lbl.gov` Workspace account (`hd == "lbl.gov"`): connects via URL only, sees full corpus (including `internal` and `restricted`).
   - Allowlisted external account: sees `visibility="external"` only (`restricted`/`unknown` documents excluded from retrieval/answers; bibliographic catalog metadata only with `previews_restricted=True` on `/v1/documents`), zero `internal` leakage.
   - Unlisted account (or `@lbl.gov` account with missing/mismatched `hd`): receives `403` at `/oauth/callback`.
5. **Static key & Streamlit regression check**:
   - Confirm `X-API-Key` still works on both `/v1/status` and `/mcp/`.
   - Confirm Streamlit app still authenticates via `BIOCIRV_API_KEY` with zero disruption.

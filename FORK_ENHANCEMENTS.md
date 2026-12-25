# Fork Enhancements (`custom/v1.73.1`)

This fork of `OpenHands/software-agent-sdk` (based on `v1.73.1`) adds four production multi-agent orchestration improvements discovered while running ~100 parallel worktree-isolated conversations:

1. **RouterLLM Condenser Fix + Env-Driven LLM Policy & Auth Indirection**
   - Unwraps `RouterLLM` to its active concrete route in `LLMSummarizingCondenserSettings.build_condenser()` and `LLMSummarizingCondenser` validation so multi-profile agent configs never deserialize a broken `model="router", base_url=None` condenser.
   - Adds `env:<VAR_NAME>` indirection on `LLM.api_key` so persisted profiles avoid storing raw API keys on disk, plus optional process-level allowlists (`OH_ALLOWED_BASE_URLS`, `OH_ALLOWED_MODELS`, `OH_REQUIRED_API_MODE`, `OH_DISALLOW_SUBSCRIPTION_AUTH`).

2. **First-Class Project Coordinator Rotation + Archive-Time Worktree Cleanup**
   - Adds `POST /api/projects/{project_id}/rotate-coordinator` to swap a project's `coordinator_conversation_id` to a fresh milestone coordinator while preserving `start_child_conversation` (`isolation="worktree"`), shared project memory, and artifacts.
   - Adds `?cleanup_worktree=true` to `POST /api/conversations/{conversation_id}/archive` to remove unshared conversation git worktrees while retaining conversation history and branches.

3. **2-Tier Nested Project Workers + Parent-Scoped Wake-Ups + Per-Child `max_iterations`**
   - Extends `start_child_conversation` with `allow_subworkers` (bounded by `OH_MAX_PROJECT_DELEGATION_DEPTH`, default `2`) and per-child `max_iterations`.
   - Routes nested worker completion wake-ups in `project_wake.py` to the spawning sub-coordinator (`parent_conversation_id`) instead of flooding the root coordinator.

4. **Schema-Validated Structured Handoff Receipts**
   - Adds optional Draft 2020-12 `handoff_schema` on `start_child_conversation` and `receipt` on `resolve_conversation`.
   - Persists validated receipts per conversation (`GET /api/conversations/{conversation_id}/handoff`) and delivers the compact JSON receipt on parent wake-up so orchestrators do not parse free-text Markdown prose.

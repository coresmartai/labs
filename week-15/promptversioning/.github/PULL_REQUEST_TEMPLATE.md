## Prompt change PR

A prompt change is a deployment. Treat this PR like a code release.

**What changed**
- Prompt version bumped: `classify@vN` -> `classify@vN+1`
- Summary of the wording change:

**Regression evidence (required)**
- [ ] `python regression_run.py classify@vN+1` run locally - score: ___ / threshold 0.80
  (CI auto-detects the prompt tag changed in this PR and gates the same tag.)
- [ ] No golden case that passed on `classify@vN` fails on `classify@vN+1` (no silent regression -
      a higher total can still hide a new miss). Check the per-case rows: the UI's
      **Compare All Versions**, or `results` from `POST /regression-check` for each version.
- [ ] Golden-set hash unchanged (the test set itself was NOT edited in this PR)
- [ ] `ACTIVE_PROMPT_VERSION` set to the new tag in the deployment environment (`.env` locally),
      and the service restarted - settings are read once at startup
- [ ] Release tagged (`git tag prompt-classify-vN+1`) after merge

**Rollback plan**
- Set `ACTIVE_PROMPT_VERSION` back to `classify@vN` and restart - old versions are kept on disk,
  so rollback is config-only.

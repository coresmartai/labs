# Upgrade Decision Log

> **The repeatable procedure.** A model upgrade is not real if it lives in someone's head.
> Every upgrade decision - including the ones where you decide to do nothing - gets an entry
> here. This is how ReliabilityKit ships with a procedure instead of *"ask the engineer who
> did it last time."*
>
> Copy the template at the bottom, fill it in, commit it in the same PR that changes
> `openai_model`. If there is no entry, the pin does not move.

## The procedure

1. **Write the rollback trigger down FIRST** - before you run anything. Decided in advance it
   is a guardrail; argued mid-incident it is a negotiation you will lose. The default lives in
   `app/config.py:rollback_trigger` and is stamped onto every `UpgradeReport`.
2. **Freeze the ruler.** Record `frozen_set_hash` from the report. One report scores both models
   in the same run - same set, same code - so the hash matters when you compare *reports*: this
   run against a later re-run (say, before the next rollout). If the hash differs, the comparison
   is meaningless - change the ruler and the measurement is gone. A matching hash is necessary,
   not sufficient: it covers the cases only. Record `scoring_prompt_sha` too - it pins the
   question the models were asked. The rest - the answer normalisation in `app/upgrade.py`,
   the system message and call settings in `app/llm.py` - is code, so record the commit the
   gate ran at (`git rev-parse --short HEAD`) and check both files are unchanged between the
   two reports' commits. Record `served_models` as well: what the provider says it ran.
3. **Run both models on the same frozen set.** `python eval_run.py`, or `POST /upgrade-check`.
4. **Read the delta against the band** (`app/upgrade.py`):
   - `delta >= 0` → **promote** (the bar is *at least as good*, not *strictly better* - a tie
     on quality that wins on cost or latency is still worth promoting)
   - `-tolerance <= delta < 0` → **hold** - a genuine human call; the band exists so you do not
     chase noise
   - `delta < -tolerance` → **rollback-risk** - keep the baseline. A regression is a regression,
     no matter how new or cheap the candidate is.
5. **Promote = canary, not cutover.** 5% → 25% → 50% → 100%, baseline stays warm the whole way,
   so rollback is a routing change and not a redeploy.
6. **Sign it.** A verdict with no name on it is a rumour.

---

## Entry template

```markdown
### <YYYY-MM-DD> · <baseline-pin> → <candidate-pin>

**1. A/B result**
| | Model id | Score | Frozen set |
|---|---|---|---|
| Baseline  | `` | __/__ = ___ | v_, N cases, hash `` |
| Candidate | `` | __/__ = ___ | same run, same hash |

- delta: ____   tolerance: ____
- Served (as reported): baseline ______ · candidate ______ · scoring prompt SHA: ______
- Gate commit: ______ · comparing with an earlier report? ☐ same hashes **and** `app/upgrade.py` /
  `app/llm.py` unchanged

**2. Verdict**
- Verdict: ☐ promote ☐ hold ☐ rollback-risk
- Signed off by: __________  Date: __________
- Reasoning (one paragraph - what the number does NOT tell you):

**3. Rollback trigger**
- Metric + threshold that halts the canary: ______________________________
- Who watches it, and where: ____________________________________________
- Decided BEFORE the rollout started? ☐ yes
```

---

## Entries

### 2026-09-01 · `gpt-5.4-mini-2026-03-17` → `gpt-5.6-luna`

**1. A/B result** — `python eval_run.py`

| | Model id | Score | Frozen set |
|---|---|---|---|
| Baseline  | `gpt-5.4-mini-2026-03-17` | 10/10 = 1.0 | v1, 10 cases, hash `cc4ef1b5a994` |
| Candidate | `gpt-5.6-luna` | 9/10 = 0.9 | v1, same hash `cc4ef1b5a994` ✓ |

- delta: **-0.1**  tolerance: **0.02**
- Ruler: one run, both models on `cc4ef1b5a994`, scoring prompt `212341ecdde5`. Gate commit:
  not recorded for this run - the next re-run records it, so the two
  reports can be compared.
- Served (as reported by the provider on a live call to each model, 2026-09-27):
  `gpt-5.4-mini-2026-03-17` · `gpt-5.6-luna` - the plain id comes back as itself; the
  vendor ships no dated variant to name.

**2. Verdict**

- Verdict: **rollback-risk** — the candidate regresses well past tolerance, so `eval_run.py`
  exits **1**. We keep the baseline pinned.
- Signed off by: *(course example — sign your own)*
- Reasoning: one row regressed. The candidate calls the crash-looping canary pod `low` where
  the frozen set says `medium`, and the baseline gets it right. One case out of ten is a 10%
  drop on a small ruler, and the direction is the one that matters: it *under*-calls
  severity, which is the failure that reaches a customer.
  **And a caveat the delta cannot show you: a score is only as good as the id it was run on.**
  `gpt-5.6-luna` has no date in its id, and the string alone cannot say whether the model
  behind it is fixed - only the vendor's docs can. It also rejects `temperature=0`, so a
  re-run can answer differently. Even a *winning* score would have cleared only this exact
  id, on this frozen set: promote exactly that id, and if the vendor does not document it as
  fixed, re-run this gate before every rollout.

**3. Rollback trigger**

- Metric + threshold: **`error_rate > 2% over a 5-minute window halts the canary`**
  (the default in `app/config.py`, stamped on the report above).
- Who watches it, and where: on-call, dashboard + pager on the canary lane.
- Decided BEFORE the rollout started? **yes** — and moot here: the gate said no, so nothing
  was routed. It carries over unchanged to the next re-run.

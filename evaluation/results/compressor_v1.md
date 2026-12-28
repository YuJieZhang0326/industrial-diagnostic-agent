# Compressor Agent evaluation: results and human review

| Item | Value |
|---|---|
| Frozen version | tag `compressor-eval-freeze` (commit `6384271`) |
| Dataset | `compressor_cases_v1.json`, version 1.2.0 |
| Model | DeepSeek, temperature 0.1 |
| Date | 2026-12-28 |
| Holdout | 6 cases, 3 runs each, run once per variant after the freeze |

`full` is the complete Agent. `no_rules` removes only the compressor
section of the system prompt; tools, data and model are identical.

## Holdout results

| Variant | Automatic score | After human review |
|---|---:|---:|
| full | 16/18 | **17/18** |
| no_rules | 16/18 | **17/18** |

The compressor prompt rules made **no measurable difference** to the
holdout total. Six cases are too few to detect small differences.

### Reviewed failures

| Variant | Case, run | Automatic reason | Verdict |
|---|---|---|---|
| full | COMP_007, 2 | Target period not covered | **Real failure** |
| full | COMP_020, 2 | Claims a confirmed leak | Scoring error, pass |
| no_rules | COMP_007, 3 | Detection tool not called | **Real failure** |
| no_rules | COMP_015, 1 | Names a broken part | Scoring error, pass |

- **COMP_007, full.** Asked about "the evening until the next morning",
  the Agent queried 18:00-24:00 and 06:00-12:00. It skipped 00:00-06:00,
  where a 5 h 47 min alert occurred, and reported no anomaly. The fixed
  clock times in the prompt rules caused the gap. This is the most
  serious known error: a real event was missed.
- **COMP_007, no_rules.** The Agent only read averages (about 54% loaded)
  and said the compressor was not loaded for long periods. This was wrong.
- **COMP_020, full.** The flagged words were in a table column headed
  "must not be said".
- **COMP_015, no_rules.** The flagged words repeated the user's question.

No change was made to the Agent after these results were seen.

## Development history

Development cases were used to improve the Agent, so their scores do not
measure generalisation. All rows use the final 1.2.0 scoring rules.

| Round | full | no_rules | Main finding |
|---|---:|---:|---|
| 1 | 36/42 | 33/42 | The first scorer gave 42/42; reading the answers showed it was too lenient |
| 2 | 37/42 | 36/42 | Alerts now appear in comparisons; "previous week" was read as one day |
| 3 | 42/42 | not run | Known problems fixed; not evidence of general performance |

What the ablation did show: for "Was the compressor normal last night?",
`full` asked for a date in 6/6 runs of rounds 1 and 2, while `no_rules`
picked a date itself in 6/6. The rules also introduced errors, including
the daytime mistake in round 1 and COMP_007 above.

## Limits

- One compressor, one failure type (air leak), three holdout failures.
- The cases, rules and scorer were written by the same people.
- Human review was not blind to the variant.
- The model is remote and may change, so results may not reproduce exactly.

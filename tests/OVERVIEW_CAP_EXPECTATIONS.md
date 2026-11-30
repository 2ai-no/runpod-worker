# Bounded overview partial results

Base: published worker source `c1bb3b3eb9752d837d81b558baa45062a6dbb948`.
Scope: local parser/engine correction and synthetic CPU regressions only.

The user-provided 30 November log reports `time_limit`, 95.079 seconds,
2902 input tokens, 2395 output tokens, 7276 response bytes, 89 physical lines,
and failure at line 41 with 41 decoded records and 40 validated observations.
This is not evidence that record 41 was truncated: it was JSON-decoded.
The published parser rejects any non-terminal record after retaining 40 objects.
Record 41's other validity and the remaining private content are unknown.

## Acceptance matrix

`done` below means exactly the existing accepted `{"done":true}` final record,
with no subsequent nonblank record. An interrupted generation is one with an
actual `time_limit` or `token_limit`; natural `eos`/`stopped` is not interruption.

| Input | Natural generation end | Known interruption |
| --- | --- | --- |
| 39 valid objects + done | 39, complete | 39, complete |
| 40 valid objects + done | 40, complete | 40, complete |
| 41 valid objects + done | First 40, partial, 1 omitted | First 40, partial, 1 omitted |
| 39 valid objects, no done | `incomplete_model_records` | 39, partial |
| 40 valid objects, no done | `incomplete_model_records` | 40, partial |
| 41 valid objects, no done | `incomplete_model_records` | First 40, partial, 1 omitted |
| Invalid object before/at the retained cap | `invalid_model_record` | Same error |
| Otherwise invalid record 41 or any later intermediate record | `invalid_model_record` | Same error; excess is not silently ignored |
| Valid prefix + unfinished final object with no trailing newline | `invalid_model_record` | Retain at most 40 valid observations, partial |
| Malformed complete/intermediate line, including newline-terminated unfinished line | `invalid_model_record` | Same error |
| Duplicate done, or any nonblank record after done | `model_records_after_done` | Same error |
| Invalid done shape or done field on an object | `invalid_model_record` | Same error |
| 1000 valid objects + done, within byte bound | First 40, partial, 960 omitted | Same capped partial result |
| Many blank lines + 40 valid objects + done, within byte bound | 40, complete; blanks do not consume the object cap | Same |
| Response exceeds existing 96 KiB byte limit | `invalid_model_json_size` | Same error |

All returned observations pass the existing field sanitizer. Excess objects also
pass that sanitizer before being counted as omitted; invalid excess still fails
the entire overview. Only the existing unfinished-final-line exception at a known
generation limit remains. The parser scans the bounded response through its end
or first error; it does not break after 40 and hide malformed later lines.
No valid observations are stored beyond the first 40 in the returned list.

## Diagnostics and v1 output

- `decoded_json_records` counts decoded JSON values, including the done marker and
  invalid shapes. `validated_objects` now counts all field-validated observations,
  including excess; `omitted_objects` counts validated observations not retained.
  The counts are syntactic/field-validation progress, not visual verification.
- Counters use fixed keys and bounded integers. The response's existing byte bound
  also bounds the records processed. Counter logging clamps to that fixed bound.
  No response tail, object values, dynamic keys, raw exception strings or response
  hashes are logged. Counters reset before every parse, including failures.
- A valid capped result logs `code=overview_object_limit`, `outcome=partial` and
  the actual generation `finish_reason`. An invalid record still logs its error
  code even after valid excess objects were omitted.
- The `sakora-vision-v1` response shape remains unchanged. Existing
  `usage.overview_complete` is 0 for capped partial output. New numeric usage
  counters are `overview_object_limits` (0/1) and `overview_omitted_objects`.
  A Norwegian incomplete/object-limit warning explains the omission. A real
  generation limit is reported separately; an EOS object cap does not invent a
  time-limit warning. Existing generation time/token counters are preserved.
- Grounding/crop processing receives only the retained observations, with its
  existing limits and human-review semantics. The handler, callback/polling,
  prompts, model pins, generation parameters, resource limits and deadlines are
  unchanged. There is no additional inference, early generation stop or retry.

## Local verification and limitations

The full CPU suite passed on Python 3.13.14:
`python -m unittest discover -s tests -v` (91 tests).
The engine regression covers v1 shape, warnings, separate limit counters, actual
finish reasons, a single overview call at 3072 tokens/95 seconds, downstream
grounding/crop bounds, and absence of private excess content in output/logs.
The scalar logging privacy/failure-isolation and existing handler/deployment tests
remain included. See [the cap regressions](test_overview_cap.py) and
[the diagnostics regressions](test_generation_diagnostics.py).

`python -m compileall -q contract.py engine.py handler.py tests` and
`git diff --check` passed. Docker CLI was not available, so the Docker test target
was not run; no dependencies were installed or upgraded.

Independent GPT-6.1 Terra review found no blockers in the final local diff and
confirmed strict excess-record validation, the matrix, separate limit reporting,
bounded scalar privacy and unchanged handler/inference boundaries. The reviewer
checked the diff and whitespace but did not independently rerun the reported CPU
suite or verify Docker availability.

This does not prove the private response will be accepted: if its excess contains
invalid objects or malformed intermediate records, rejection remains intentional.
Nor does it prove visual correctness, full coverage, lower runtime/cost or a fix
for the earlier private image. No model/GPU run, new image/release, provider change,
Cloudflare change or vendor/ZIP sync is included. A separately coordinated release
and any subsequent live test remain separate operations.

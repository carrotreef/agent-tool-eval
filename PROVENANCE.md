# Provenance

This standalone project implements a general JSONL evaluator inspired by
the original single-step scoring and paired trace comparison in
[Commerce Agent P2](https://github.com/carrotreef/ai-algorithms-infra-portfolio/tree/main/commerce-agent/p2)
and coverage checks in [P1](https://github.com/carrotreef/ai-algorithms-infra-portfolio/tree/main/commerce-agent/p1).
Sources were verified against the public main branch by Git blob hash:

- P2 evaluate.py: cbf75bdff87d76ac4df15450c579431ab8b2f161
- P2 replay.py: 0edede981dfe6aa9ad296dccb35c54705750b2c9
- P1 report.py: d4c71990c1e55fe0498e29d689ab8d77bdfad9a7
- P2 results/calls.jsonl: 7ccbeefd4d710424a7552636a2325298ae14789a
- P2 results/summary.json: ec1039e4fde1bc384cf476d291a026898efaae75

The previous project authors state the 48 requests, catalog and policies are
fictitious. `tools/import_p2.py` converts the pinned source log into the
bundled structured JSONL fixture; the script checks its Git blob hash, drops
raw model outputs, prompts, notes and other unneeded text, and preserves actual
per-arm proposal, dispatch status, result evidence and timing. Original
domain-invalid proposals are mapped to null. Dispatch is reconstructed from
the source evaluator's documented terminal status (not from gold labels).
The baseline and all candidate counts are regression-tested against the
original experiment. Timing is copied from the saved experiment and not
measured by this replay.

To regenerate, obtain the original public file, then run
`python tools/import_p2.py /path/to/calls.jsonl examples/p2-replay`.
No model weights, external datasets, credentials or research files are
included. The previous MIT copyright notice is retained in LICENSE; original
fixture derivation and new implementation are AI-assisted. No third-party
runtime Python packages are required.

The repeated-run example under `examples/repeated/` is a newly authored
synthetic test fixture with illustrative trial outcomes and timings. It is
not a real model benchmark. The paired bootstrap and multi-run score code
is the standalone project's original implementation.

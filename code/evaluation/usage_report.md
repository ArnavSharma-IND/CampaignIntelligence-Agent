# Token Usage and Cost Analysis

- **Scored Requests Processed**: 500
- **Cases Receiving Live AI/LLM Analysis**: 0
- **Cases Receiving Live VLM Visual Inspection**: 0
- **Cases Using Deterministic/Metadata Fallback**: 500

## Model Usage Summary

| Provider | Model | Successful Calls | Failed Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens/Req | Estimated Cost (USD) | Cost/Req (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| local-deterministic | analytical-engine (SQLite + PIL + OpenCV) | 0 | 0 | 0 | 0 | 0 | 0.00 | $0.0000 | $0.000000 |

## Local Computations (Zero Token Cost)

- SQLite ingestion, `as_of` cutoff filtering, denominator-preserving metric aggregation, A/B arm pooling, constrained budget optimization, and `PIL`/`OpenCV` media inspection ran 100% locally with zero external LLM API calls.

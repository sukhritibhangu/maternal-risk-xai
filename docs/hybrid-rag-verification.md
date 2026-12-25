# MATCAREai hybrid RAG verification

On 25 December 2026, all six synthetic assessments on [MATCAREai](https://matcareai.onrender.com/) returned hybrid results after deployment of [e307933](https://github.com/sukhritibhangu/maternal-risk-xai/commit/e30793364cde5f48406deba05494220fbe2b2af6). The mean response time was 9.0 seconds. No run fell back to keyword-only search.

## Production observations

| Run | Demonstration profile | Seconds | Search rounds | Suggestions | Sources cited |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | Glucose and haemoglobin | 12.4 | 2 | 3 | WHO, NICE NG3, NICE NG201 |
| 2 | Raised blood pressure | 5.8 | 1 | 2 | NICE NG201, WHO |
| 3 | Glucose and haemoglobin | 7.9 | 1 | 2 | WHO, NICE NG3 |
| 4 | Raised blood pressure | 9.2 | 1 | 2 | NICE NG201, WHO |
| 5 | Glucose and haemoglobin | 14.9 | 2 | 2 | WHO, NICE NG3 |
| 6 | Raised blood pressure | 4.0 | 1 | 1 | NICE NG201 |

[Guideline sources and scope](guideline-summaries.md) · [Word citation document](MATCAREai-references.docx)

## How to repeat the check

1. Use the built-in demonstration profiles in the order above. Wait 18 seconds between completed assessments and the next request. Use synthetic values only.
2. For each POST to `/api/assess`, inspect `suggestions.loop`. Confirm that `status` and `semantic_status` are both `ready`, `search` is `hybrid`, and `generated_cards` is positive.
3. For each generated suggestion, check that it has evidence, that each passage is verified and cited, and that each quoted sentence appears in the stored passage. Record failures and fallback responses as well as successes.

## Offline checks

With the project dependencies installed, run the following from the repository root.

```sh
python -m unittest test_ai_guidance test_gemini_transport test_rag test_query_retrieval.QueryTests
```

All 48 selected tests passed. They include mocked provider failures, retry limits, source filtering and fresh-store restoration. The full application suite was not confirmed locally because Windows blocked a SHAP dependency.

## Limits

The original provider failure was intermittent and its cause remains unknown. Both profiles also succeeded immediately before deployment. Six successful runs cannot establish long-term availability or isolate the effect of retries. Source selection varied between runs. Quotation matching checks provenance only. It does not establish clinical relevance, accuracy or individual suitability.

# CiteLode Controlled Arm Comparison (`backend=snapshot`, `driver=claude`)

| Arm | Returned model | Completion | Gold Recall | Trap Avoidance | Truncation | Payload Tok (Exp+Ver) | Conv Tok | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b0` | swe-2-max | 45.8% | — | — (hits=0) | 100.0% | 243498.7 (69108+174390) | 1169752.3 | 319649.7 |
| `b1` | swe-2-max | 54.2% | — | — (hits=0) | 100.0% | 83124.7 (73104+10020) | 1181577.5 | 302414.2 |
| `ours_no_sec_weight` | swe-2-max | 95.8% | — | — (hits=0) | 100.0% | 30796.5 (14921+15876) | 423828.1 (in:396222/out:27606) | 297176.4 |
| `ours_full` | swe-2-max | 95.8% | — | — (hits=0) | 100.0% | 35796.5 (18003+17794) | 528410.5 (in:499652/out:28758) | 302572.5 |

## Token Accounting & Evaluation Scope Notes
- **Tool Payload Token Method**: `tiktoken:cl100k_base` (local measurement over serialized MCP tool return strings; NOT provider billing).
- **Conversation Token Method**: `local_fallback_estimate:tiktoken:cl100k_base+provider_api_usage, provider_api_usage` (only `provider_api_usage` represents genuine LLM API `prompt_tokens + completion_tokens`; local scripted estimates never masquerade as provider invoices).

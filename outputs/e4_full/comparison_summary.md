# CiteLode Controlled Arm Comparison (`backend=live`, `driver=claude`)

| Arm | Returned model | Completion | Gold Recall | Trap Avoidance | Truncation | Payload Tok (Exp+Ver) | Conv Tok | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bare_agent` | swe-2-max | 100.0% | — | — (hits=0) | 100.0% | 12408.2 (11585+823) | 94518.9 (in:86614/out:7905) | 157990.7 |
| `ours_full` | swe-2-max | 100.0% | — | — (hits=0) | 100.0% | 11536.2 (6701+4835) | 115778.1 (in:107762/out:8016) | 132410.4 |

## Token Accounting & Evaluation Scope Notes
- **Tool Payload Token Method**: `tiktoken:cl100k_base` (local measurement over serialized MCP tool return strings; NOT provider billing).
- **Conversation Token Method**: `provider_api_usage` (only `provider_api_usage` represents genuine LLM API `prompt_tokens + completion_tokens`; local scripted estimates never masquerade as provider invoices).

# CiteLode Controlled Arm Comparison (`backend=live`, `driver=claude`)

| Arm | Returned model | Completion | Gold Recall | Trap Avoidance | Truncation | Payload Tok (Exp+Ver) | Conv Tok | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bare_agent` | swe-2-max | 100.0% | — | — (hits=0) | 100.0% | 32275.0 (30808+1467) | 283452.0 (in:263867/out:19585) | 236163.8 |
| `ours_full` | swe-2-max | 100.0% | — | — (hits=0) | 100.0% | 10386.0 (5250+5136) | 107651.0 (in:99299/out:8352) | 165481.2 |

## Token Accounting & Evaluation Scope Notes
- **Tool Payload Token Method**: `tiktoken:cl100k_base` (local measurement over serialized MCP tool return strings; NOT provider billing).
- **Conversation Token Method**: `provider_api_usage` (only `provider_api_usage` represents genuine LLM API `prompt_tokens + completion_tokens`; local scripted estimates never masquerade as provider invoices).

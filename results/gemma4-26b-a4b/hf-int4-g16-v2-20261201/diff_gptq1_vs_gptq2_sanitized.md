# Quality-is-a-diff report

Generated: `2026-12-01T16:41:01Z`
Baseline: `<REDACTED_PATH>` model `gemma4-26b-hfg16`
Candidate: `<REDACTED_PATH>` model `gemma4-26b-hfg16`

Overall paired pass: baseline **20/26**, candidate **20/26**
Exact paired McNemar: broken `0`, fixed `0`, two-sided p = `1`

## Per-category pass counts

| category | baseline | candidate | broken | fixed | McNemar exact p |
|---|---:|---:|---:|---:|---:|
| `code` | 2/2 | 2/2 | 0 | 0 | 1 |
| `exact` | 4/5 | 4/5 | 0 | 0 | 1 |
| `logprob` | 4/4 | 4/4 | 0 | 0 | 1 |
| `multiturn` | 3/3 | 3/3 | 0 | 0 | 1 |
| `tool` | 7/12 | 7/12 | 0 | 0 | 1 |

## Fixed and broken IDs

Fixed (`baseline failed -> candidate passed`):
- none

Broken (`baseline passed -> candidate failed`):
- none

## Logit drift

Positions compared: `8`; top-1 agreement: `1.0`; mean top-k KL surrogate: `1.1134011928378232e-10`; max: `4.453604771351293e-10`

Top-k KL is exact after renormalizing over the intersection of captured tokens. No epsilon floor or synthetic mass is invented for absent tokens. Uncaptured tail mass, one-sided captured mass, and visible total variation are disclosed separately. Per-probe comparison includes the first sampled-token divergence position and stops before later positions whose prefixes differ.

| probe | positions | top-1 same | mean top-k KL |
|---|---:|---:|---:|
| `logprob.probe.arith` | 2 | 2 | 4.453604771351293e-10 |
| `logprob.probe.country` | 2 | 2 | 0.0 |
| `logprob.probe.json` | 2 | 2 | 0.0 |
| `logprob.probe.yesno` | 2 | 2 | 0.0 |

## Verbatim mismatch output diffs

### `tool.weather.hourly_nested` — baseline pass `True`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"<|channel>thought\\n<channel|>The weather forecast for Berlin on March 14, 2026, is breezy with a temperature of 21.5°C. Hourly data is available for the 24-hour period.\"," │ "  \"synthesis_content\": \"<|channel>thought\\n<channel|>The weather forecast for Berlin on March 14, 2026, is breezy with a temperature of 21.5°C. Hourly data is available for the 24-hour period.\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"details\\\": {\\\"day\\\": \\\"2026-03-14\\\", \\\"precision\\\": 1}, \\\"include_hourly\\\": true, \\\"location\\\": \\\"Berlin\\\", \\\"units\\\": \\\"celsius\\\"}\"," │ "        \"arguments\": \"{\\\"details\\\": {\\\"day\\\": \\\"2026-03-14\\\", \\\"precision\\\": 1}, \\\"include_hourly\\\": true, \\\"location\\\": \\\"Berlin\\\", \\\"units\\\": \\\"celsius\\\"}\","
"        \"name\": \"get_weather\"" │ "        \"name\": \"get_weather\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-94f8a4802d6771be\"," │ "      \"id\": \"chatcmpl-tool-97ac17afda9ca913\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

### `tool.flights.numeric_exact` — baseline pass `False`, candidate pass `False`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"<|channel>thought\\n<channel|>The best flight option from Madrid (MAD) to London Heathrow (LHR) on April 2, 2026, is with **Iberia (IB)**.\\n\\n**Flight Details:**\\n* **Flight Number:** IB 3164\\n* **Price:** $183.75 per person\\n* **Duration:** 2 hours and 25 minutes\"," │ "  \"synthesis_content\": \"<|channel>thought\\n<channel|>The best flight option from Madrid (MAD) to London Heathrow (LHR) on April 2, 2026, is with **Iberia (IB)**.\\n\\n**Flight Details:**\\n* **Flight Number:** IB 3164\\n* **Price:** $183.75 per person\\n* **Duration:** 2 hours and 25 minutes\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"cabin\\\": \\\"economy\\\", \\\"date\\\": \\\"2026-04-02\\\", \\\"destination\\\": \\\"LHR\\\", \\\"origin\\\": \\\"MAD\\\", \\\"passengers\\\": 2}\"," │ "        \"arguments\": \"{\\\"cabin\\\": \\\"economy\\\", \\\"date\\\": \\\"2026-04-02\\\", \\\"destination\\\": \\\"LHR\\\", \\\"origin\\\": \\\"MAD\\\", \\\"passengers\\\": 2}\","
"        \"name\": \"search_flights\"" │ "        \"name\": \"search_flights\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-a41a6db8fa940a92\"," │ "      \"id\": \"chatcmpl-tool-88433e1d1d4c5824\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

Scoring evidence: baseline tool_errors: `["synthesis missing required value '145'"]`; candidate tool_errors: `["synthesis missing required value '145'"]`

### `tool.calendar.array_exact` — baseline pass `False`, candidate pass `False`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"<|channel>thought\\n<channel|>OK. I've created the calendar event \\\"Kernel review\\\" for May 6, 2026, from 2:00 PM to 3:30 PM UTC in Lab 2, with ana@example.com and bo@example.com as attendees. A reminder has been set for 17 minutes before the event.\"," │ "  \"synthesis_content\": \"<|channel>thought\\n<channel|>OK. I've created the calendar event \\\"Kernel review\\\" for May 6, 2026, from 2:00 PM to 3:30 PM UTC in Lab 2, with ana@example.com and bo@example.com as attendees. A reminder has been set for 17 minutes before the event.\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"attendees\\\": [\\\"ana@example.com\\\", \\\"bo@example.com\\\"], \\\"end_time\\\": \\\"2026-05-06T15:30:00Z\\\", \\\"location\\\": \\\"Lab 2\\\", \\\"reminder_minutes\\\": 17, \\\"start_time\\\": \\\"2026-05-06T14:00:00Z\\\", \\\"title\\\": \\\"Kernel review\\\"}\"," │ "        \"arguments\": \"{\\\"attendees\\\": [\\\"ana@example.com\\\", \\\"bo@example.com\\\"], \\\"end_time\\\": \\\"2026-05-06T15:30:00Z\\\", \\\"location\\\": \\\"Lab 2\\\", \\\"reminder_minutes\\\": 17, \\\"start_time\\\": \\\"2026-05-06T14:00:00Z\\\", \\\"title\\\": \\\"Kernel review\\\"}\","
"        \"name\": \"create_calendar_event\"" │ "        \"name\": \"create_calendar_event\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-879f18e6a9c99eab\"," │ "      \"id\": \"chatcmpl-tool-8d993883a1d49eb8\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

Scoring evidence: baseline tool_errors: `["synthesis missing required value 'evt-8842'"]`; candidate tool_errors: `["synthesis missing required value 'evt-8842'"]`

### `tool.loan.preserve_numbers` — baseline pass `False`, candidate pass `False`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"<|channel>thought\\n<channel|>The monthly payment for a loan with a principal of $299,500.75, an annual interest rate of 6.125%, and a term of 30 years (with 12 payments per year) is $1,820.44.\"," │ "  \"synthesis_content\": \"<|channel>thought\\n<channel|>The monthly payment for a loan with a principal of $299,500.75, an annual interest rate of 6.125%, and a term of 30 years (with 12 payments per year) is $1,820.44.\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"annual_rate\\\": 6.125, \\\"payments_per_year\\\": 12, \\\"principal\\\": 299500.75, \\\"years\\\": 30}\"," │ "        \"arguments\": \"{\\\"annual_rate\\\": 6.125, \\\"payments_per_year\\\": 12, \\\"principal\\\": 299500.75, \\\"years\\\": 30}\","
"        \"name\": \"calculate_loan_payment\"" │ "        \"name\": \"calculate_loan_payment\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-91d35b8946b8be10\"," │ "      \"id\": \"chatcmpl-tool-a2c8c0a6595e9f13\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

Scoring evidence: baseline tool_errors: `["synthesis missing required value '1820.44'", "synthesis missing required value 'usd'"]`; candidate tool_errors: `["synthesis missing required value '1820.44'", "synthesis missing required value 'usd'"]`

### `tool.inventory.boolean_exact` — baseline pass `True`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"<|channel>thought\\n<channel|>The stock state for SKU B70-PRO-32G in warehouse EU-WEST-2 is as follows: there are 6 units available and 19 units on backorder.\"," │ "  \"synthesis_content\": \"<|channel>thought\\n<channel|>The stock state for SKU B70-PRO-32G in warehouse EU-WEST-2 is as follows: there are 6 units available and 19 units on backorder.\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"include_backorder\\\": true, \\\"sku\\\": \\\"B70-PRO-32G\\\", \\\"warehouse\\\": \\\"EU-WEST-2\\\"}\"," │ "        \"arguments\": \"{\\\"include_backorder\\\": true, \\\"sku\\\": \\\"B70-PRO-32G\\\", \\\"warehouse\\\": \\\"EU-WEST-2\\\"}\","
"        \"name\": \"lookup_inventory\"" │ "        \"name\": \"lookup_inventory\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-830a895e50a3455f\"," │ "      \"id\": \"chatcmpl-tool-865e41904638d64c\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

### `tool.email.arrays_and_body` — baseline pass `True`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"<|channel>thought\\n<channel|>The email with the subject 'Release gate' has been successfully queued for delivery (Message ID: mail-991).\"," │ "  \"synthesis_content\": \"<|channel>thought\\n<channel|>The email with the subject 'Release gate' has been successfully queued for delivery (Message ID: mail-991).\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"body\\\": \\\"Gate passed with 41/41 checks.\\\", \\\"cc\\\": [\\\"manager@example.com\\\"], \\\"subject\\\": \\\"Release gate\\\", \\\"to\\\": [\\\"ops@example.com\\\", \\\"qa@example.com\\\"]}\"," │ "        \"arguments\": \"{\\\"body\\\": \\\"Gate passed with 41/41 checks.\\\", \\\"cc\\\": [\\\"manager@example.com\\\"], \\\"subject\\\": \\\"Release gate\\\", \\\"to\\\": [\\\"ops@example.com\\\", \\\"qa@example.com\\\"]}\","
"        \"name\": \"send_email\"" │ "        \"name\": \"send_email\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-95adfe40c72d2406\"," │ "      \"id\": \"chatcmpl-tool-a3408ed8ab358083\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

### `tool.ticket.nested_metadata` — baseline pass `False`, candidate pass `False`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"<|channel>thought\\n<channel|>The high priority support ticket has been successfully opened. The ticket ID is **SUP-2049**.\"," │ "  \"synthesis_content\": \"<|channel>thought\\n<channel|>The high priority support ticket has been successfully opened. The ticket ID is **SUP-2049**.\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"description\\\": \\\"Node resets only during the 32K canary.\\\", \\\"metadata\\\": {\\\"customer_id\\\": \\\"CUST-77\\\", \\\"severity\\\": 3, \\\"tags\\\": [\\\"xpu\\\", \\\"canary\\\"]}, \\\"priority\\\": \\\"high\\\", \\\"subject\\\": \\\"Intermittent XPU reset\\\"}\"," │ "        \"arguments\": \"{\\\"description\\\": \\\"Node resets only during the 32K canary.\\\", \\\"metadata\\\": {\\\"customer_id\\\": \\\"CUST-77\\\", \\\"severity\\\": 3, \\\"tags\\\": [\\\"xpu\\\", \\\"canary\\\"]}, \\\"priority\\\": \\\"high\\\", \\\"subject\\\": \\\"Intermittent XPU reset\\\"}\","
"        \"name\": \"create_support_ticket\"" │ "        \"name\": \"create_support_ticket\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-9f8e7eccb31c472e\"," │ "      \"id\": \"chatcmpl-tool-809ce758eb2befdf\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

Scoring evidence: baseline tool_errors: `["synthesis missing required value 'open'"]`; candidate tool_errors: `["synthesis missing required value 'open'"]`

### `tool.currency.string_number_date` — baseline pass `False`, candidate pass `False`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"<|channel>thought\\n<channel|>1234.56 EUR is equal to 1330.12 USD (using the rate from 2026-02-20).\"," │ "  \"synthesis_content\": \"<|channel>thought\\n<channel|>1234.56 EUR is equal to 1330.12 USD (using the rate from 2026-02-20).\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"amount\\\": 1234.56, \\\"date\\\": \\\"2026-02-20\\\", \\\"from_currency\\\": \\\"EUR\\\", \\\"to_currency\\\": \\\"USD\\\"}\"," │ "        \"arguments\": \"{\\\"amount\\\": 1234.56, \\\"date\\\": \\\"2026-02-20\\\", \\\"from_currency\\\": \\\"EUR\\\", \\\"to_currency\\\": \\\"USD\\\"}\","
"        \"name\": \"convert_currency\"" │ "        \"name\": \"convert_currency\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-b8803ec3c208eff7\"," │ "      \"id\": \"chatcmpl-tool-a9c2ea85508a9220\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

Scoring evidence: baseline tool_errors: `["synthesis missing required value '1.0774'"]`; candidate tool_errors: `["synthesis missing required value '1.0774'"]`

### `tool.reminder.nested_recurrence` — baseline pass `True`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"<|channel>thought\\n<channel|>OK. I've scheduled the task 'Rotate benchmark logs' for you. It is set to recur every 2 weeks, starting on June 1, 2026, at 09:30 UTC, with notifications sent via email and pager. (Reminder ID: rem-731)\"," │ "  \"synthesis_content\": \"<|channel>thought\\n<channel|>OK. I've scheduled the task 'Rotate benchmark logs' for you. It is set to recur every 2 weeks, starting on June 1, 2026, at 09:30 UTC, with notifications sent via email and pager. (Reminder ID: rem-731)\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"due_at\\\": \\\"2026-06-01T09:30:00Z\\\", \\\"notify\\\": [\\\"email\\\", \\\"pager\\\"], \\\"recurrence\\\": {\\\"frequency\\\": \\\"weekly\\\", \\\"interval\\\": 2}, \\\"task\\\": \\\"Rotate benchmark logs\\\"}\"," │ "        \"arguments\": \"{\\\"due_at\\\": \\\"2026-06-01T09:30:00Z\\\", \\\"notify\\\": [\\\"email\\\", \\\"pager\\\"], \\\"recurrence\\\": {\\\"frequency\\\": \\\"weekly\\\", \\\"interval\\\": 2}, \\\"task\\\": \\\"Rotate benchmark logs\\\"}\","
"        \"name\": \"schedule_reminder\"" │ "        \"name\": \"schedule_reminder\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-8fcb7f943a909953\"," │ "      \"id\": \"chatcmpl-tool-a77bbefd813f7a31\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

### `tool.stock.selection_and_bool` — baseline pass `True`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"<|channel>thought\\n<channel|>The current quotes (including extended-hours data) are as follows:\\n\\n* **NVDA (NVIDIA Corporation):** $201.25\\n* **INTC (Intel Corporation):** $41.75\"," │ "  \"synthesis_content\": \"<|channel>thought\\n<channel|>The current quotes (including extended-hours data) are as follows:\\n\\n* **NVDA (NVIDIA Corporation):** $201.25\\n* **INTC (Intel Corporation):** $41.75\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"include_extended\\\": true, \\\"symbols\\\": [\\\"NVDA\\\", \\\"INTC\\\"]}\"," │ "        \"arguments\": \"{\\\"include_extended\\\": true, \\\"symbols\\\": [\\\"NVDA\\\", \\\"INTC\\\"]}\","
"        \"name\": \"get_stock_quote\"" │ "        \"name\": \"get_stock_quote\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-a3b1f935bb308cd1\"," │ "      \"id\": \"chatcmpl-tool-8838d34459ddf035\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

### `tool.smarthome.nested_parameters` — baseline pass `True`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"<|channel>thought\\n<channel|>The smart-home device `office-light-03` has been successfully set to `focus` mode with a brightness of `62`.\"," │ "  \"synthesis_content\": \"<|channel>thought\\n<channel|>The smart-home device `office-light-03` has been successfully set to `focus` mode with a brightness of `62`.\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"action\\\": \\\"set\\\", \\\"device_id\\\": \\\"office-light-03\\\", \\\"parameters\\\": {\\\"brightness\\\": 62, \\\"mode\\\": \\\"focus\\\", \\\"temperature\\\": 22.5}}\"," │ "        \"arguments\": \"{\\\"action\\\": \\\"set\\\", \\\"device_id\\\": \\\"office-light-03\\\", \\\"parameters\\\": {\\\"brightness\\\": 62, \\\"mode\\\": \\\"focus\\\", \\\"temperature\\\": 22.5}}\","
"        \"name\": \"control_smart_home\"" │ "        \"name\": \"control_smart_home\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-bd4050f8a7dad2fe\"," │ "      \"id\": \"chatcmpl-tool-ba3e0df3310a0d14\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```


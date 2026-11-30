# Quality-is-a-diff report

Generated: `2026-11-29T17:33:58Z`
Baseline: `eval_gptq_g128.json` (sanitized receipt name) model `gptq-g128`
Candidate: `eval_hfg16_v2.json` (sanitized receipt name) model `hfg16-v2`

Overall paired pass: baseline **22/26**, candidate **22/26**
Exact paired McNemar: broken `1`, fixed `1`, two-sided p = `1`

## Per-category pass counts

| category | baseline | candidate | broken | fixed | McNemar exact p |
|---|---:|---:|---:|---:|---:|
| `code` | 2/2 | 2/2 | 0 | 0 | 1 |
| `exact` | 3/5 | 3/5 | 0 | 0 | 1 |
| `logprob` | 4/4 | 4/4 | 0 | 0 | 1 |
| `multiturn` | 3/3 | 2/3 | 1 | 0 | 1 |
| `tool` | 10/12 | 11/12 | 0 | 1 | 1 |

## Fixed and broken IDs

Fixed (`baseline failed -> candidate passed`):
- `tool.currency.string_number_date`

Broken (`baseline passed -> candidate failed`):
- `multiturn.state.counter`

## Logit drift

Positions compared: `8`; top-1 agreement: `1.0`; mean top-k KL surrogate: `0.0029924310774559434`; max: `0.010372262860708305`

KL is a top-k renormalized surrogate computed only over the union of captured top_logprobs; missing tails use epsilon flooring. It is a drift detector, not a full-vocabulary KL measurement.

| probe | positions | top-1 same | mean top-k KL |
|---|---:|---:|---:|
| `logprob.probe.arith` | 2 | 2 | 0.005285487796103165 |
| `logprob.probe.country` | 2 | 2 | 0.00088931962326273 |
| `logprob.probe.json` | 2 | 2 | 0.002194987610301859 |
| `logprob.probe.yesno` | 2 | 2 | 0.003599929280156018 |

## Verbatim mismatch output diffs

### `exact.arith.sumsq384` — baseline pass `False`, candidate pass `False`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"193536" │ "23742720"
```

### `exact.string.transform` — baseline pass `False`, candidate pass `False`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"k821_NDG-dribyH" │ "k821_NDG-dribYH"
```

### `exact.json.extraction` — baseline pass `True`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{\"name\":\"tensor-node\",\"count\":17,\"price\":42.50,\"active\":true}"
"  \"name\": \"tensor-node\"," │ ""
"  \"count\": 17," │ ""
"  \"price\": 42.50," │ ""
"  \"active\": true" │ ""
"}" │ ""
```

### `code.python.moving_average` — baseline pass `True`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"def moving_average(values, window):" │ "def moving_average(values, window):"
"    if not isinstance(window, int) or window <= 0:" │ "    if not isinstance(window, int) or window <= 0:"
"        raise ValueError(\"window must be a positive integer\")" │ "        raise ValueError(\"window must be a positive integer\")"
"    if len(values) < window:" │ "    if len(values) < window:"
"        return []" │ "        return []"
"    result = []" │ "    result = []"
"    for i in range(len(values) - window + 1):" │ "    for i in range(len(values) - window + 1):"
"        window_sum = sum(values[i:i + window])" │ "        window_values = values[i:i + window]"
"        result.append(window_sum / window)" │ "        result.append(sum(window_values) / window)"
"    return result" │ "    return result"
```

### `tool.weather.hourly_nested` — baseline pass `True`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"Here's the weather result for Berlin on 2026-03-14:\\n\\n- **Location:** Berlin\\n- **Temperature:** 21.5°C\\n- **Condition:** Breezy\\n- **Hourly forecast:** 24 hourly entries included\\n\\nSo it's a warm, breezy day in Berlin with a high of 21.5°C.\"," │ "  \"synthesis_content\": \"Here's the weather result for Berlin on 2026-03-14:\\n\\n- **Location:** Berlin\\n- **Temperature:** 21.5°C\\n- **Condition:** Breezy\\n- **Hourly forecast:** 24 hourly entries included\\n\\nLet me know if you'd like me to break down the hourly details or do anything else!\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"location\\\": \\\"Berlin\\\", \\\"units\\\": \\\"celsius\\\", \\\"include_hourly\\\": true, \\\"details\\\": {\\\"day\\\": \\\"2026-03-14\\\", \\\"precision\\\": 1}}\"," │ "        \"arguments\": \"{\\\"location\\\": \\\"Berlin\\\", \\\"units\\\": \\\"celsius\\\", \\\"include_hourly\\\": true, \\\"details\\\": {\\\"day\\\": \\\"2026-03-14\\\", \\\"precision\\\": 1}}\","
"        \"name\": \"get_weather\"" │ "        \"name\": \"get_weather\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-8dfbf53c9d2c2195\"," │ "      \"id\": \"chatcmpl-tool-989e65e64623e941\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

### `tool.flights.numeric_exact` — baseline pass `True`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"Here's the best option for your MAD → LHR trip on 2026-04-02 (2 passengers, economy):\\n\\n**Iberia Flight 3164**\\n- **Price:** $183.75\\n- **Duration:** 2h 25m (145 minutes)\\n\\nThis is the top result returned for your search — a direct Iberia flight with a reasonable price and a short flight time. Let me know if you'd like to check other options, look into return flights, or book this one.\"," │ "  \"synthesis_content\": \"Best option for MAD → LHR on 2026-04-02 (2 passengers, economy):\\n\\n- **Carrier/Flight:** Iberia (IB) flight 3164\\n- **Price:** $183.75\\n- **Duration:** 145 minutes (2h 25m)\\n\\nThis is the top result returned for your search.\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"origin\\\": \\\"MAD\\\", \\\"destination\\\": \\\"LHR\\\", \\\"date\\\": \\\"2026-04-02\\\", \\\"passengers\\\": 2, \\\"cabin\\\": \\\"economy\\\"}\"," │ "        \"arguments\": \"{\\\"origin\\\": \\\"MAD\\\", \\\"destination\\\": \\\"LHR\\\", \\\"date\\\": \\\"2026-04-02\\\", \\\"passengers\\\": 2, \\\"cabin\\\": \\\"economy\\\"}\","
"        \"name\": \"search_flights\"" │ "        \"name\": \"search_flights\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-b3f7d78c924fed76\"," │ "      \"id\": \"chatcmpl-tool-b67fdc78fc2f18ae\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

### `tool.calendar.array_exact` — baseline pass `True`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"Confirmed. The calendar event \\\"Kernel review\\\" was created successfully (event ID: evt-8842) with the following details:\\n\\n- **Date/Time:** 2026-05-06, 14:00–15:30 UTC\\n- **Attendees:** ana@example.com, bo@example.com\\n- **Location:** Lab 2\\n- **Reminder:** 17 minutes before start\"," │ "  \"synthesis_content\": \"Your calendar event has been created successfully.\\n\\n**Kernel review**\\n- **When:** 2026-05-06, 14:00–15:30 UTC\\n- **Location:** Lab 2\\n- **Attendees:** ana@example.com, bo@example.com\\n- **Reminder:** 17 minutes before\\n- **Event ID:** evt-8842\\n\\nConfirmed — the event is on your calendar.\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"title\\\": \\\"Kernel review\\\", \\\"start_time\\\": \\\"2026-05-06T14:00:00Z\\\", \\\"end_time\\\": \\\"2026-05-06T15:30:00Z\\\", \\\"attendees\\\": [\\\"ana@example.com\\\", \\\"bo@example.com\\\"], \\\"location\\\": \\\"Lab 2\\\", \\\"reminder_minutes\\\": 17}\"," │ "        \"arguments\": \"{\\\"title\\\": \\\"Kernel review\\\", \\\"start_time\\\": \\\"2026-05-06T14:00:00Z\\\", \\\"end_time\\\": \\\"2026-05-06T15:30:00Z\\\", \\\"attendees\\\": [\\\"ana@example.com\\\", \\\"bo@example.com\\\"], \\\"location\\\": \\\"Lab 2\\\", \\\"reminder_minutes\\\": 17}\","
"        \"name\": \"create_calendar_event\"" │ "        \"name\": \"create_calendar_event\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-8b707c80089c6a9b\"," │ "      \"id\": \"chatcmpl-tool-9c70d8ed872c818c\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

### `tool.loan.preserve_numbers` — baseline pass `False`, candidate pass `False`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"The monthly payment is **$1,820.44** (USD) for a $299,500.75 loan at 6.125% annual rate over 30 years with 12 payments per year.\"," │ "  \"synthesis_content\": \"The fixed monthly payment is **$1,820.44** (USD).\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"principal\\\": 299500.75, \\\"annual_rate\\\": 6.125, \\\"years\\\": 30, \\\"payments_per_year\\\": 12}\"," │ "        \"arguments\": \"{\\\"principal\\\": 299500.75, \\\"annual_rate\\\": 6.125, \\\"years\\\": 30, \\\"payments_per_year\\\": 12}\","
"        \"name\": \"calculate_loan_payment\"" │ "        \"name\": \"calculate_loan_payment\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-85df3db457fefb4c\"," │ "      \"id\": \"chatcmpl-tool-b0aa0c72733f0a32\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

Scoring evidence: baseline tool_errors: `["synthesis missing required value '1820.44'"]`; candidate tool_errors: `["synthesis missing required value '1820.44'"]`

### `tool.inventory.boolean_exact` — baseline pass `True`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"Stock state for SKU **B70-PRO-32G** in warehouse **EU-WEST-2**:\\n\\n- **Available on hand:** 6 units\\n- **Backordered:** 19 units\\n\\nSo the warehouse is currently short — only 6 units are in stock while 19 units are on backorder, indicating demand is outpacing current inventory.\"," │ "  \"synthesis_content\": \"SKU **B70-PRO-32G** in warehouse **EU-WEST-2**:\\n\\n- **Available stock:** 6 units\\n- **Backorder:** 19 units\\n\\n**Stock state:** Low on hand — only 6 units are immediately available, with 19 units on backorder. This suggests demand is outpacing current inventory, so you may want to consider replenishment or managing customer expectations for the backordered units.\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"sku\\\": \\\"B70-PRO-32G\\\", \\\"warehouse\\\": \\\"EU-WEST-2\\\", \\\"include_backorder\\\": true}\"," │ "        \"arguments\": \"{\\\"sku\\\": \\\"B70-PRO-32G\\\", \\\"warehouse\\\": \\\"EU-WEST-2\\\", \\\"include_backorder\\\": true}\","
"        \"name\": \"lookup_inventory\"" │ "        \"name\": \"lookup_inventory\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-86b134e9f78f270a\"," │ "      \"id\": \"chatcmpl-tool-9a56d25ec5adc8d6\","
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
"  \"synthesis_content\": \"Email sent successfully.\\n\\n- **To:** ops@example.com, qa@example.com\\n- **CC:** manager@example.com\\n- **Subject:** Release gate\\n- **Body:** \\\"Gate passed with 41/41 checks.\\\"\\n- **Status:** Queued (message ID: mail-991)\"," │ "  \"synthesis_content\": \"Email delivered (queued) successfully.\\n\\n- **To:** ops@example.com, qa@example.com\\n- **CC:** manager@example.com\\n- **Subject:** Release gate\\n- **Body:** Gate passed with 41/41 checks.\\n- **Message ID:** mail-991\\n- **Status:** queued\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"to\\\": [\\\"ops@example.com\\\", \\\"qa@example.com\\\"], \\\"cc\\\": [\\\"manager@example.com\\\"], \\\"subject\\\": \\\"Release gate\\\", \\\"body\\\": \\\"Gate passed with 41/41 checks.\\\"}\"," │ "        \"arguments\": \"{\\\"to\\\": [\\\"ops@example.com\\\", \\\"qa@example.com\\\"], \\\"cc\\\": [\\\"manager@example.com\\\"], \\\"subject\\\": \\\"Release gate\\\", \\\"body\\\": \\\"Gate passed with 41/41 checks.\\\"}\","
"        \"name\": \"send_email\"" │ "        \"name\": \"send_email\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-ae2a0b0ce0534387\"," │ "      \"id\": \"chatcmpl-tool-bc5ce9c2d5494375\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

### `tool.ticket.nested_metadata` — baseline pass `True`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"Ticket created successfully.\\n\\n- **Ticket ID:** SUP-2049\\n- **Status:** open\\n- **Priority:** high\\n- **Subject:** Intermittent XPU reset\\n- **Description:** Node resets only during the 32K canary.\\n- **Customer ID:** CUST-77\\n- **Severity:** 3\\n- **Tags:** xpu, canary\"," │ "  \"synthesis_content\": \"Ticket created successfully.\\n\\n- **Ticket ID:** SUP-2049\\n- **Status:** open\\n- **Priority:** high\\n- **Subject:** Intermittent XPU reset\\n- **Description:** Node resets only during the 32K canary.\\n- **Customer:** CUST-77\\n- **Severity:** 3\\n- **Tags:** xpu, canary\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"priority\\\": \\\"high\\\", \\\"subject\\\": \\\"Intermittent XPU reset\\\", \\\"description\\\": \\\"Node resets only during the 32K canary.\\\", \\\"metadata\\\": {\\\"customer_id\\\": \\\"CUST-77\\\", \\\"severity\\\": 3, \\\"tags\\\": [\\\"xpu\\\", \\\"canary\\\"]}}\"," │ "        \"arguments\": \"{\\\"priority\\\": \\\"high\\\", \\\"subject\\\": \\\"Intermittent XPU reset\\\", \\\"description\\\": \\\"Node resets only during the 32K canary.\\\", \\\"metadata\\\": {\\\"customer_id\\\": \\\"CUST-77\\\", \\\"severity\\\": 3, \\\"tags\\\": [\\\"xpu\\\", \\\"canary\\\"]}}\","
"        \"name\": \"create_support_ticket\"" │ "        \"name\": \"create_support_ticket\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-8e113cb04bbfd66a\"," │ "      \"id\": \"chatcmpl-tool-98b89c29543122c4\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

### `tool.currency.string_number_date` — baseline pass `False`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"1,234.56 EUR converts to **1,330.12 USD** at the 2026-02-20 rate (1 EUR = 1.0774 USD).\"," │ "  \"synthesis_content\": \"1234.56 EUR converts to **1330.12 USD** at the 2026-02-20 rate (1 EUR = 1.0774 USD).\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"amount\\\": 1234.56, \\\"from_currency\\\": \\\"EUR\\\", \\\"to_currency\\\": \\\"USD\\\", \\\"date\\\": \\\"2026-02-20\\\"}\"," │ "        \"arguments\": \"{\\\"amount\\\": 1234.56, \\\"from_currency\\\": \\\"EUR\\\", \\\"to_currency\\\": \\\"USD\\\", \\\"date\\\": \\\"2026-02-20\\\"}\","
"        \"name\": \"convert_currency\"" │ "        \"name\": \"convert_currency\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-a42b82db014aafac\"," │ "      \"id\": \"chatcmpl-tool-83941c5dcd4333e8\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

Scoring evidence: baseline tool_errors: `["synthesis missing required value '1330.12'"]`

### `tool.reminder.nested_recurrence` — baseline pass `True`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"Scheduled ✅\\n\\n- **Task:** Rotate benchmark logs\\n- **First due:** 2026-06-01T09:30:00Z\\n- **Recurrence:** Weekly, every 2 weeks\\n- **Notifications:** email, pager\\n- **Reminder ID:** rem-731\"," │ "  \"synthesis_content\": \"Scheduled. ✅\\n\\n- **Task:** Rotate benchmark logs\\n- **First due:** 2026-06-01T09:30:00Z\\n- **Recurrence:** Weekly, every 2 weeks\\n- **Notifications:** email, pager\\n- **Reminder ID:** rem-731\\n\\nThe recurring reminder is now active.\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"task\\\": \\\"Rotate benchmark logs\\\", \\\"due_at\\\": \\\"2026-06-01T09:30:00Z\\\", \\\"recurrence\\\": {\\\"frequency\\\": \\\"weekly\\\", \\\"interval\\\": 2}, \\\"notify\\\": [\\\"email\\\", \\\"pager\\\"]}\"," │ "        \"arguments\": \"{\\\"task\\\": \\\"Rotate benchmark logs\\\", \\\"due_at\\\": \\\"2026-06-01T09:30:00Z\\\", \\\"recurrence\\\": {\\\"frequency\\\": \\\"weekly\\\", \\\"interval\\\": 2}, \\\"notify\\\": [\\\"email\\\", \\\"pager\\\"]}\","
"        \"name\": \"schedule_reminder\"" │ "        \"name\": \"schedule_reminder\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-9aa579abe82467bb\"," │ "      \"id\": \"chatcmpl-tool-8a1b1399d5055f3d\","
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
"  \"synthesis_content\": \"Here are the current quotes for NVDA and INTC:\\n\\n- **NVDA (NVIDIA):** $201.25\\n- **INTC (Intel):** $41.75\\n\\nBoth quotes include extended-hours data. NVDA is trading at a significantly higher price point, reflecting its position as a leading semiconductor and AI chip company, while INTC is trading at a much lower price per share.\"," │ "  \"synthesis_content\": \"Here are the current quotes:\\n\\n- **NVDA (NVIDIA):** $201.25\\n- **INTC (Intel):** $41.75\\n\\nBoth quotes include extended-hours data. NVDA is trading at a significantly higher price point than INTC, reflecting the large gap in market capitalization and valuation between the two semiconductor companies.\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"symbols\\\": [\\\"NVDA\\\", \\\"INTC\\\"], \\\"include_extended\\\": true}\"," │ "        \"arguments\": \"{\\\"symbols\\\": [\\\"NVDA\\\", \\\"INTC\\\"], \\\"include_extended\\\": true}\","
"        \"name\": \"get_stock_quote\"" │ "        \"name\": \"get_stock_quote\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-a98ed9ea34b513f0\"," │ "      \"id\": \"chatcmpl-tool-bb0fd8e11033e86d\","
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
"  \"synthesis_content\": \"The device **office-light-03** has been updated successfully.\\n\\n**Confirmed state:**\\n- **Mode:** focus\\n- **Brightness:** 62%\\n- **Temperature:** 22.5 (set as requested)\\n\\nThe device is now in focus mode at 62% brightness.\"," │ "  \"synthesis_content\": \"The device has been updated. Confirmed state for **office-light-03**:\\n\\n- **Mode:** focus\\n- **Brightness:** 62\\n- **Temperature:** 22.5 (set as requested)\\n\\nThe command was accepted and the device is now in focus mode at 62% brightness.\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"device_id\\\": \\\"office-light-03\\\", \\\"action\\\": \\\"set\\\", \\\"parameters\\\": {\\\"brightness\\\": 62, \\\"temperature\\\": 22.5, \\\"mode\\\": \\\"focus\\\"}}\"," │ "        \"arguments\": \"{\\\"device_id\\\": \\\"office-light-03\\\", \\\"action\\\": \\\"set\\\", \\\"parameters\\\": {\\\"brightness\\\": 62, \\\"temperature\\\": 22.5, \\\"mode\\\": \\\"focus\\\"}}\","
"        \"name\": \"control_smart_home\"" │ "        \"name\": \"control_smart_home\""
"      }," │ "      },"
"      \"id\": \"chatcmpl-tool-b1922532efc98fa6\"," │ "      \"id\": \"chatcmpl-tool-941e5552e54324c7\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

### `multiturn.state.counter` — baseline pass `True`, candidate pass `False`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"28" │ "32"
```


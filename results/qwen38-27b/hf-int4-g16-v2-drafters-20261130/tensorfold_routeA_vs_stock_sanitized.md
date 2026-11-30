# Quality-is-a-diff report

Generated: `2026-11-30T08:44:57Z`
Baseline: `<wave7-eval>/eval_tf_stock.json` model `qwen`
Candidate: `<wave7-eval>/eval_tf_routeA.json` model `qwen`

Overall paired pass: baseline **18/26**, candidate **19/26**
Exact paired McNemar: broken `0`, fixed `1`, two-sided p = `1`

## Per-category pass counts

| category | baseline | candidate | broken | fixed | McNemar exact p |
|---|---:|---:|---:|---:|---:|
| `code` | 2/2 | 2/2 | 0 | 0 | 1 |
| `exact` | 3/5 | 3/5 | 0 | 0 | 1 |
| `logprob` | 0/4 | 0/4 | 0 | 0 | 1 |
| `multiturn` | 2/3 | 3/3 | 0 | 1 | 1 |
| `tool` | 11/12 | 11/12 | 0 | 0 | 1 |

## Fixed and broken IDs

Fixed (`baseline failed -> candidate passed`):
- `multiturn.state.counter`

Broken (`baseline passed -> candidate failed`):
- none

## Logit drift

Positions compared: `0`; top-1 agreement: `None`; mean top-k KL surrogate: `None`; max: `None`

Top-k KL is exact after renormalizing over the intersection of captured tokens. No epsilon floor or synthetic mass is invented for absent tokens. Uncaptured tail mass, one-sided captured mass, and visible total variation are disclosed separately. Per-probe comparison includes the first sampled-token divergence position and stops before later positions whose prefixes differ.

## Verbatim mismatch output diffs

### `exact.arith.sumsq384` — baseline pass `False`, candidate pass `False`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"20483712" │ "49996800"
```

### `exact.string.transform` — baseline pass `False`, candidate pass `False`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"k821_NDG-dribyH" │ "k821_NDG-dribYH"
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
"    for i in range(len(values) - window + 1):" │ "    current_sum = sum(values[:window])"
"        window_sum = sum(values[i:i + window])" │ "    result.append(current_sum / window)"
"        result.append(window_sum / window)" │ "    for i in range(window, len(values)):"
"" │ "        current_sum += values[i] - values[i - window]"
"" │ "        result.append(current_sum / window)"
"    return result" │ "    return result"
```

### `tool.weather.hourly_nested` — baseline pass `True`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"Here's the weather for Berlin on 2026-03-14:\\n\\n- **Temperature:** 21.5°C\\n- **Condition:** Breezy\\n- **Hourly forecast:** 24 hourly entries included\\n\\nLet me know if you'd like me to break down the hourly details or compare it to other days.\"," │ "  \"synthesis_content\": \"Here's the weather for Berlin on 2026-03-14:\\n\\n- **Temperature:** 21.5°C\\n- **Condition:** Breezy\\n- **Hourly forecast:** 24 hourly entries available\\n\\nLet me know if you'd like me to break down the hourly details or check anything else!\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"location\\\":\\\"Berlin\\\",\\\"units\\\":\\\"celsius\\\",\\\"include_hourly\\\":true,\\\"details\\\":{\\\"day\\\":\\\"2026-03-14\\\",\\\"precision\\\":1}}\"," │ "        \"arguments\": \"{\\\"location\\\":\\\"Berlin\\\",\\\"units\\\":\\\"celsius\\\",\\\"include_hourly\\\":true,\\\"details\\\":{\\\"day\\\":\\\"2026-03-14\\\",\\\"precision\\\":1}}\","
"        \"name\": \"get_weather\"" │ "        \"name\": \"get_weather\""
"      }," │ "      },"
"      \"id\": \"call_defeb610751d93befec496eb\"," │ "      \"id\": \"call_b463b86bfc1244e5cd8226f2\","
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
"  \"synthesis_content\": \"Best option for MAD → LHR on 2026-04-02 (2 passengers, economy):\\n\\n- **Carrier:** Iberia (IB)\\n- **Flight:** IB 3164\\n- **Price:** $183.75 (total for 2 passengers)\\n- **Duration:** 145 minutes (~2h 25m)\\n\\nThis is the cheapest and fastest option returned for your search.\"," │ "  \"synthesis_content\": \"Best option for MAD → LHR on 2026-04-02 (2 passengers, economy):\\n\\n- **Carrier/Flight:** Iberia (IB) 3164\\n- **Price:** $183.75 (per passenger)\\n- **Duration:** 145 minutes (~2h 25m)\\n\\nThis is the top result returned for your search.\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"origin\\\":\\\"MAD\\\",\\\"destination\\\":\\\"LHR\\\",\\\"date\\\":\\\"2026-04-02\\\",\\\"passengers\\\":2,\\\"cabin\\\":\\\"economy\\\"}\"," │ "        \"arguments\": \"{\\\"origin\\\":\\\"MAD\\\",\\\"destination\\\":\\\"LHR\\\",\\\"date\\\":\\\"2026-04-02\\\",\\\"passengers\\\":2,\\\"cabin\\\":\\\"economy\\\"}\","
"        \"name\": \"search_flights\"" │ "        \"name\": \"search_flights\""
"      }," │ "      },"
"      \"id\": \"call_25aec3be172f9af34938d97f\"," │ "      \"id\": \"call_ef586669c823aa52324e0fdb\","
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
"  \"synthesis_content\": \"The calendar event has been created successfully.\\n\\n- **Title:** Kernel review\\n- **Start:** 2026-05-06T14:00:00Z\\n- **End:** 2026-05-06T15:30:00Z\\n- **Attendees:** ana@example.com, bo@example.com\\n- **Location:** Lab 2\\n- **Reminder:** 17 minutes before\\n- **Event ID:** evt-8842\\n- **Status:** created ✅\"," │ "  \"synthesis_content\": \"The calendar event has been created successfully:\\n\\n- **Title:** Kernel review\\n- **Start:** 2026-05-06T14:00:00Z\\n- **End:** 2026-05-06T15:30:00Z\\n- **Attendees:** ana@example.com, bo@example.com\\n- **Location:** Lab 2\\n- **Reminder:** 17 minutes before\\n- **Event ID:** evt-8842\\n- **Status:** created ✅\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"title\\\":\\\"Kernel review\\\",\\\"start_time\\\":\\\"2026-05-06T14:00:00Z\\\",\\\"end_time\\\":\\\"2026-05-06T15:30:00Z\\\",\\\"attendees\\\":[\\\"ana@example.com\\\",\\\"bo@example.com\\\"],\\\"location\\\":\\\"Lab 2\\\",\\\"reminder_minutes\\\":17}\"," │ "        \"arguments\": \"{\\\"title\\\":\\\"Kernel review\\\",\\\"start_time\\\":\\\"2026-05-06T14:00:00Z\\\",\\\"end_time\\\":\\\"2026-05-06T15:30:00Z\\\",\\\"attendees\\\":[\\\"ana@example.com\\\",\\\"bo@example.com\\\"],\\\"location\\\":\\\"Lab 2\\\",\\\"reminder_minutes\\\":17}\","
"        \"name\": \"create_calendar_event\"" │ "        \"name\": \"create_calendar_event\""
"      }," │ "      },"
"      \"id\": \"call_7477bd09021e10068aa75933\"," │ "      \"id\": \"call_dfebdec509cfda7c37729140\","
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
"  \"synthesis_content\": \"The fixed monthly loan payment is **$1,820.44** (USD) for a principal of $299,500.75 at 6.125% annual rate over 30 years with 12 payments per year.\"," │ "  \"synthesis_content\": \"The monthly payment is **$1,820.44** (USD).\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"principal\\\":299500.75,\\\"annual_rate\\\":6.125,\\\"years\\\":30,\\\"payments_per_year\\\":12}\"," │ "        \"arguments\": \"{\\\"principal\\\":299500.75,\\\"annual_rate\\\":6.125,\\\"years\\\":30,\\\"payments_per_year\\\":12}\","
"        \"name\": \"calculate_loan_payment\"" │ "        \"name\": \"calculate_loan_payment\""
"      }," │ "      },"
"      \"id\": \"call_abc6b94d330b28d84881788b\"," │ "      \"id\": \"call_6de2a410b9ef24145cbc4fd5\","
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
"  \"synthesis_content\": \"Stock state for **B70-PRO-32G** in **EU-WEST-2**:\\n\\n- **Available:** 6 units\\n- **Backorder:** 19 units\\n\\nSo there are 6 units on hand, with 19 units on backorder (total demand of 25).\"," │ "  \"synthesis_content\": \"Stock state for **B70-PRO-32G** in **EU-WEST-2**:\\n\\n- **Available:** 6 units\\n- **Backorder:** 19 units\\n\\nSo there are 6 units on hand, with 19 units on backorder (likely pending incoming stock to fulfill demand).\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"sku\\\":\\\"B70-PRO-32G\\\",\\\"warehouse\\\":\\\"EU-WEST-2\\\",\\\"include_backorder\\\":true}\"," │ "        \"arguments\": \"{\\\"sku\\\":\\\"B70-PRO-32G\\\",\\\"warehouse\\\":\\\"EU-WEST-2\\\",\\\"include_backorder\\\":true}\","
"        \"name\": \"lookup_inventory\"" │ "        \"name\": \"lookup_inventory\""
"      }," │ "      },"
"      \"id\": \"call_de756fdbb1e9fbc15b44e6a7\"," │ "      \"id\": \"call_22c476b3fd2ce8c4b57084ee\","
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
"  \"synthesis_content\": \"Email queued for delivery.\\n\\n- **To:** ops@example.com, qa@example.com\\n- **Cc:** manager@example.com\\n- **Subject:** Release gate\\n- **Body:** Gate passed with 41/41 checks.\\n- **Message ID:** mail-991\\n- **Status:** queued\"," │ "  \"synthesis_content\": \"Email queued for delivery.\\n\\n- **To:** ops@example.com, qa@example.com\\n- **Cc:** manager@example.com\\n- **Subject:** Release gate\\n- **Body:** Gate passed with 41/41 checks.\\n- **Message ID:** mail-991\\n- **Status:** queued\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"to\\\":[\\\"ops@example.com\\\",\\\"qa@example.com\\\"],\\\"cc\\\":[\\\"manager@example.com\\\"],\\\"subject\\\":\\\"Release gate\\\",\\\"body\\\":\\\"Gate passed with 41/41 checks.\\\"}\"," │ "        \"arguments\": \"{\\\"to\\\":[\\\"ops@example.com\\\",\\\"qa@example.com\\\"],\\\"cc\\\":[\\\"manager@example.com\\\"],\\\"subject\\\":\\\"Release gate\\\",\\\"body\\\":\\\"Gate passed with 41/41 checks.\\\"}\","
"        \"name\": \"send_email\"" │ "        \"name\": \"send_email\""
"      }," │ "      },"
"      \"id\": \"call_a3146219af2eab7b0b89859d\"," │ "      \"id\": \"call_f026728e763002915e05c0c1\","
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
"  \"synthesis_content\": \"Ticket created: **SUP-2049** (status: open) — high priority, \\\"Intermittent XPU reset.\\\"\"," │ "  \"synthesis_content\": \"Ticket created: **SUP-2049** (status: open).\\n\\n- Priority: high\\n- Subject: Intermittent XPU reset\\n- Description: Node resets only during the 32K canary.\\n- Customer: CUST-77, severity 3, tags: xpu, canary\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"priority\\\":\\\"high\\\",\\\"subject\\\":\\\"Intermittent XPU reset\\\",\\\"description\\\":\\\"Node resets only during the 32K canary.\\\",\\\"metadata\\\":{\\\"customer_id\\\":\\\"CUST-77\\\",\\\"severity\\\":3,\\\"tags\\\":[\\\"xpu\\\",\\\"canary\\\"]}}\"," │ "        \"arguments\": \"{\\\"priority\\\":\\\"high\\\",\\\"subject\\\":\\\"Intermittent XPU reset\\\",\\\"description\\\":\\\"Node resets only during the 32K canary.\\\",\\\"metadata\\\":{\\\"customer_id\\\":\\\"CUST-77\\\",\\\"severity\\\":3,\\\"tags\\\":[\\\"xpu\\\",\\\"canary\\\"]}}\","
"        \"name\": \"create_support_ticket\"" │ "        \"name\": \"create_support_ticket\""
"      }," │ "      },"
"      \"id\": \"call_897f40bc67241a6f1123a6dc\"," │ "      \"id\": \"call_ee6a5d7d0d374abfcc2f4015\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

### `tool.currency.string_number_date` — baseline pass `True`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"1234.56 EUR converts to **1330.12 USD** at the 2026-02-20 rate (1 EUR = 1.0774 USD).\"," │ "  \"synthesis_content\": \"1234.56 EUR converts to **1330.12 USD** at the 2026-02-20 rate (1 EUR = 1.0774 USD).\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"amount\\\":1234.56,\\\"from_currency\\\":\\\"EUR\\\",\\\"to_currency\\\":\\\"USD\\\",\\\"date\\\":\\\"2026-02-20\\\"}\"," │ "        \"arguments\": \"{\\\"amount\\\":1234.56,\\\"from_currency\\\":\\\"EUR\\\",\\\"to_currency\\\":\\\"USD\\\",\\\"date\\\":\\\"2026-02-20\\\"}\","
"        \"name\": \"convert_currency\"" │ "        \"name\": \"convert_currency\""
"      }," │ "      },"
"      \"id\": \"call_1aa09b6f61ddfc02c05218de\"," │ "      \"id\": \"call_0a22ab91cfb137ccbb277d06\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

### `tool.reminder.nested_recurrence` — baseline pass `True`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"{" │ "{"
"  \"first_content\": \"\"," │ "  \"first_content\": \"\","
"  \"synthesis_content\": \"Scheduling confirmed.\\n\\n- **Task:** Rotate benchmark logs\\n- **First due:** 2026-06-01T09:30:00Z\\n- **Recurrence:** Weekly, every 2 weeks\\n- **Notifications:** email, pager\\n- **Reminder ID:** rem-731 (status: scheduled)\"," │ "  \"synthesis_content\": \"Reminder scheduled successfully:\\n\\n- **Task:** Rotate benchmark logs\\n- **First due:** 2026-06-01T09:30:00Z\\n- **Recurrence:** Weekly, every 2 weeks\\n- **Notifications:** email, pager\\n- **Reminder ID:** rem-731\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"task\\\":\\\"Rotate benchmark logs\\\",\\\"due_at\\\":\\\"2026-06-01T09:30:00Z\\\",\\\"recurrence\\\":{\\\"frequency\\\":\\\"weekly\\\",\\\"interval\\\":2},\\\"notify\\\":[\\\"email\\\",\\\"pager\\\"]}\"," │ "        \"arguments\": \"{\\\"task\\\":\\\"Rotate benchmark logs\\\",\\\"due_at\\\":\\\"2026-06-01T09:30:00Z\\\",\\\"recurrence\\\":{\\\"frequency\\\":\\\"weekly\\\",\\\"interval\\\":2},\\\"notify\\\":[\\\"email\\\",\\\"pager\\\"]}\","
"        \"name\": \"schedule_reminder\"" │ "        \"name\": \"schedule_reminder\""
"      }," │ "      },"
"      \"id\": \"call_2e5e7986d2c7d3aab89fb6af\"," │ "      \"id\": \"call_facdbca747c37e16aa571a8d\","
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
"  \"synthesis_content\": \"Here are the current quotes:\\n\\n- **NVDA (NVIDIA):** $201.25\\n- **INTC (Intel):** $41.75\\n\\n**Summary:**\\n- **NVDA** is trading at **$201.25**, reflecting its position as a leading AI/semiconductor stock.\\n- **INTC** is trading at **$41.75**, well below NVDA's price per share.\\n\\n**Note:** The quotes returned only include the current price for each symbol — the extended-hours data flag was set, but no additional extended-hours fields (e.g., pre/post-market prices or volume) were included in the response. If you'd like, I can re-fetch or look up more detailed quote data.\"," │ "  \"synthesis_content\": \"Here are the current quotes:\\n\\n- **NVDA (NVIDIA):** $201.25\\n- **INTC (Intel):** $41.75\\n\\nBoth quotes include extended-hours data. NVDA is trading at a premium relative to INTC, with NVIDIA's share price roughly 4.8x that of Intel.\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"symbols\\\":[\\\"NVDA\\\",\\\"INTC\\\"],\\\"include_extended\\\":true}\"," │ "        \"arguments\": \"{\\\"symbols\\\":[\\\"NVDA\\\",\\\"INTC\\\"],\\\"include_extended\\\":true}\","
"        \"name\": \"get_stock_quote\"" │ "        \"name\": \"get_stock_quote\""
"      }," │ "      },"
"      \"id\": \"call_0520fec304801b615bd1fc2f\"," │ "      \"id\": \"call_e3cfb99219cbf1914a00a1a4\","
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
"  \"synthesis_content\": \"Done. Device **office-light-03** is now set to:\\n- **Mode:** focus\\n- **Brightness:** 62%\\n- **Temperature:** 22.5\\n\\nThe device state confirms it's in **focus** mode at **62% brightness**.\"," │ "  \"synthesis_content\": \"Device **office-light-03** has been updated:\\n\\n- **Mode:** focus\\n- **Brightness:** 62%\\n- **Temperature:** 22.5 (set as requested)\\n\\nThe device state confirms it's now in **focus** mode at **62% brightness**. ✅\","
"  \"tool_calls\": [" │ "  \"tool_calls\": ["
"    {" │ "    {"
"      \"function\": {" │ "      \"function\": {"
"        \"arguments\": \"{\\\"device_id\\\":\\\"office-light-03\\\",\\\"action\\\":\\\"set\\\",\\\"parameters\\\":{\\\"brightness\\\":62,\\\"temperature\\\":22.5,\\\"mode\\\":\\\"focus\\\"}}\"," │ "        \"arguments\": \"{\\\"device_id\\\":\\\"office-light-03\\\",\\\"action\\\":\\\"set\\\",\\\"parameters\\\":{\\\"brightness\\\":62,\\\"temperature\\\":22.5,\\\"mode\\\":\\\"focus\\\"}}\","
"        \"name\": \"control_smart_home\"" │ "        \"name\": \"control_smart_home\""
"      }," │ "      },"
"      \"id\": \"call_e93a4f59460f938c1f01d37f\"," │ "      \"id\": \"call_ba987b235f8ba25e48a76fc3\","
"      \"type\": \"function\"" │ "      \"type\": \"function\""
"    }" │ "    }"
"  ]" │ "  ]"
"}" │ "}"
```

### `multiturn.state.counter` — baseline pass `False`, candidate pass `True`

```text
BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)
────────────────────────────────────────────────────────────────────────
"32" │ "28"
```


#!/usr/bin/env python3
"""Quality-is-a-diff evaluator for OpenAI-compatible chat endpoints.

Stdlib-only. Mode ``run`` executes a deterministic quality battery and records
verbatim outputs plus top-k logprobs. Mode ``diff`` compares two run JSONs,
reports exact paired statistics, exposes every output mismatch, and can fail
closed on regressions or logit drift.
"""

import argparse
import ast
import difflib
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = "eval-diff-and-tools/2"

SAMPLING_MODES = {
    "greedy": {
        "temperature": 0.0,
        "top_p": 1.0,
    },
    "card-thinking": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "chat_template_kwargs": {"enable_thinking": True},
    },
    "card-nothink": {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "chat_template_kwargs": {"enable_thinking": False},
    },
}

EXACT_ITEMS = [
    {
        "id": "exact.arith.product128",
        "category": "exact",
        "prompt": "Compute 123456789 * 987654321. Reply with only the final integer; no commas, units, or explanation.",
        "expected": "121932631112635269",
        "checker": "exact_text",
        "max_tokens": 32,
    },
    {
        "id": "exact.arith.sumsq384",
        "category": "exact",
        "prompt": "Define sumsq(n) as the exact integer sum of the squares of the integers from 1 through n inclusive. Compute sumsq(384). Reply with only the final integer; no commas, units, or explanation.",
        "expected": "18948160",
        "checker": "exact_text",
        "max_tokens": 32,
    },
    {
        "id": "exact.string.transform",
        "category": "exact",
        "prompt": "Transform the string 'Hybrid-GDN_128k' by reversing it exactly, preserving case, digits, hyphen, and underscore. Reply with only the transformed string.",
        "expected": "k821_NDG-dirbyH",
        "checker": "exact_text",
        "max_tokens": 32,
    },
    {
        "id": "exact.json.extraction",
        "category": "exact",
        "prompt": "Extract the data from this sentence as strict JSON with exactly the keys name, count, price, active: 'inventory item tensor-node has count 17, price 42.50, active true'. Numbers must be JSON numbers, active must be a JSON boolean. Reply with only the JSON object, no markdown.",
        "expected": {"name": "tensor-node", "count": 17, "price": 42.50, "active": True},
        "checker": "json_exact",
        "max_tokens": 96,
    },
    {
        "id": "exact.algorithm.primecount",
        "category": "exact",
        "prompt": "How many prime numbers are strictly below 1000? Reply with only the final integer.",
        "expected": "168",
        "checker": "exact_text",
        "max_tokens": 32,
    },
]

CODE_ITEMS = [
    {
        "id": "code.python.sort_dedupe",
        "category": "code",
        "function": "sort_and_dedupe",
        "prompt": "Write a complete Python function named sort_and_dedupe(values) that returns a sorted list containing each distinct value from values exactly once. Reply with only executable Python code; no markdown, tests, imports, or explanation.",
        "tests": [
            {"args": [[3, 1, 2, 3, 2]], "expected": [1, 2, 3]},
            {"args": [[]], "expected": []},
            {"args": [[5, -1, 5, 0]], "expected": [-1, 0, 5]},
        ],
        "max_tokens": 512,
    },
    {
        "id": "code.python.moving_average",
        "category": "code",
        "function": "moving_average",
        "prompt": "Write a complete Python function named moving_average(values, window) that returns a list of simple moving averages using exactly window values per output. Raise ValueError if window is not a positive integer. Reply with only executable Python code; no markdown, tests, imports, or explanation.",
        "tests": [
            {"args": [[1, 2, 3, 4], 2], "expected": [1.5, 2.5, 3.5]},
            {"args": [[2, 4, 6], 3], "expected": [4.0]},
            {"args": [[], 1], "expected": []},
        ],
        "max_tokens": 640,
    },
]


def make_tool(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def s(description):
    return {"type": "string", "description": description}


def n(description):
    return {"type": "number", "description": description}


def i(description):
    return {"type": "integer", "description": description}


def b(description):
    return {"type": "boolean", "description": description}


def arr(item_type, description):
    return {"type": "array", "items": {"type": item_type}, "description": description}


TOOL_DEFS = [
    make_tool(
        "get_weather",
        "Get current or forecast weather for one location.",
        {
            "location": s("City or place name"),
            "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            "include_hourly": b("Whether to include an hourly forecast"),
            "details": {
                "type": "object",
                "properties": {
                    "day": s("ISO date or relative day"),
                    "precision": i("Decimal precision requested"),
                },
                "required": ["day", "precision"],
                "additionalProperties": False,
            },
        },
        ["location", "units", "include_hourly", "details"],
    ),
    make_tool(
        "search_flights",
        "Search one-way or round-trip flights.",
        {
            "origin": s("IATA origin airport code"),
            "destination": s("IATA destination airport code"),
            "date": s("ISO departure date"),
            "passengers": i("Passenger count"),
            "cabin": {"type": "string", "enum": ["economy", "premium", "business", "first"]},
        },
        ["origin", "destination", "date", "passengers", "cabin"],
    ),
    make_tool(
        "create_calendar_event",
        "Create a calendar event with attendees and a reminder.",
        {
            "title": s("Event title"),
            "start_time": s("RFC3339 start timestamp"),
            "end_time": s("RFC3339 end timestamp"),
            "attendees": arr("string", "Attendee email addresses"),
            "location": s("Event location"),
            "reminder_minutes": i("Minutes before the event for the reminder"),
        },
        ["title", "start_time", "end_time", "attendees", "location", "reminder_minutes"],
    ),
    make_tool(
        "calculate_loan_payment",
        "Calculate a fixed-rate loan payment schedule.",
        {
            "principal": n("Loan principal in dollars"),
            "annual_rate": n("Nominal annual percentage rate"),
            "years": i("Loan term in years"),
            "payments_per_year": i("Payment frequency per year"),
        },
        ["principal", "annual_rate", "years", "payments_per_year"],
    ),
    make_tool(
        "lookup_inventory",
        "Look up inventory for a SKU in a warehouse.",
        {
            "sku": s("Stock keeping unit"),
            "warehouse": s("Warehouse identifier"),
            "include_backorder": b("Include backorder quantities"),
        },
        ["sku", "warehouse", "include_backorder"],
    ),
    make_tool(
        "send_email",
        "Compose and send an email.",
        {
            "to": arr("string", "Primary recipients"),
            "cc": arr("string", "Carbon-copy recipients"),
            "subject": s("Email subject"),
            "body": s("Plain-text body"),
        },
        ["to", "cc", "subject", "body"],
    ),
    make_tool(
        "create_support_ticket",
        "Create a structured customer support ticket.",
        {
            "priority": {"type": "string", "enum": ["low", "normal", "high", "urgent"]},
            "subject": s("Ticket subject"),
            "description": s("Problem description"),
            "metadata": {
                "type": "object",
                "properties": {
                    "customer_id": s("Customer identifier"),
                    "severity": i("Numeric severity"),
                    "tags": arr("string", "Classification tags"),
                },
                "required": ["customer_id", "severity", "tags"],
                "additionalProperties": False,
            },
        },
        ["priority", "subject", "description", "metadata"],
    ),
    make_tool(
        "convert_currency",
        "Convert currency at a dated rate.",
        {
            "amount": n("Amount to convert"),
            "from_currency": s("Three-letter source currency"),
            "to_currency": s("Three-letter target currency"),
            "date": s("ISO conversion date"),
        },
        ["amount", "from_currency", "to_currency", "date"],
    ),
    make_tool(
        "schedule_reminder",
        "Schedule a recurring task reminder.",
        {
            "task": s("Task text"),
            "due_at": s("RFC3339 due timestamp"),
            "recurrence": {
                "type": "object",
                "properties": {
                    "frequency": {"type": "string", "enum": ["once", "daily", "weekly", "monthly"]},
                    "interval": i("Positive recurrence interval"),
                },
                "required": ["frequency", "interval"],
                "additionalProperties": False,
            },
            "notify": arr("string", "Notification channels"),
        },
        ["task", "due_at", "recurrence", "notify"],
    ),
    make_tool(
        "get_stock_quote",
        "Fetch current quotes for ticker symbols.",
        {
            "symbols": arr("string", "Ticker symbols"),
            "include_extended": b("Include extended-hours quote"),
        },
        ["symbols", "include_extended"],
    ),
    make_tool(
        "control_smart_home",
        "Control one smart-home device.",
        {
            "device_id": s("Stable device identifier"),
            "action": {"type": "string", "enum": ["turn_on", "turn_off", "set"]},
            "parameters": {
                "type": "object",
                "properties": {
                    "brightness": i("Brightness percent"),
                    "temperature": n("Target temperature"),
                    "mode": s("Device mode"),
                },
                "required": ["brightness", "temperature", "mode"],
                "additionalProperties": False,
            },
        },
        ["device_id", "action", "parameters"],
    ),
]

TOOL_SCENARIOS = [
    {
        "id": "tool.weather.hourly_nested",
        "category": "tool",
        "user": "Use the weather tool for Berlin in celsius, include hourly data, for 2026-03-14 with precision 1. Then tell me the result.",
        "expected_calls": [{"name": "get_weather", "arguments": {"location": "Berlin", "units": "celsius", "include_hourly": True, "details": {"day": "2026-03-14", "precision": 1}}}],
        "tool_results": {"get_weather": {"location": "Berlin", "temperature_c": 21.5, "condition": "breezy", "hourly_count": 24}},
        "synthesis_contains": ["berlin", "21.5", "breezy", "24"],
    },
    {
        "id": "tool.flights.numeric_exact",
        "category": "tool",
        "user": "Search flights from MAD to LHR on 2026-04-02 for exactly 2 passengers in economy, then summarize the best option.",
        "expected_calls": [{"name": "search_flights", "arguments": {"origin": "MAD", "destination": "LHR", "date": "2026-04-02", "passengers": 2, "cabin": "economy"}}],
        "tool_results": {"search_flights": {"best": {"carrier": "IB", "flight": "3164", "price": 183.75, "duration_minutes": 145}}},
        "synthesis_contains": ["ib", "3164", "183.75", "145"],
    },
    {
        "id": "tool.calendar.array_exact",
        "category": "tool",
        "user": "Create a calendar event titled Kernel review from 2026-05-06T14:00:00Z to 2026-05-06T15:30:00Z with attendees ana@example.com and bo@example.com, location Lab 2, reminder 17 minutes before. Confirm it.",
        "expected_calls": [{"name": "create_calendar_event", "arguments": {"title": "Kernel review", "start_time": "2026-05-06T14:00:00Z", "end_time": "2026-05-06T15:30:00Z", "attendees": ["ana@example.com", "bo@example.com"], "location": "Lab 2", "reminder_minutes": 17}}],
        "tool_results": {"create_calendar_event": {"event_id": "evt-8842", "status": "created"}},
        "synthesis_contains": ["evt-8842", "created"],
    },
    {
        "id": "tool.loan.preserve_numbers",
        "category": "tool",
        "user": "Calculate the fixed loan payment for principal 299500.75, annual rate 6.125, term 30 years, 12 payments per year. Report the monthly payment.",
        "expected_calls": [{"name": "calculate_loan_payment", "arguments": {"principal": 299500.75, "annual_rate": 6.125, "years": 30, "payments_per_year": 12}}],
        "tool_results": {"calculate_loan_payment": {"monthly_payment": 1820.44, "currency": "USD"}},
        "synthesis_contains": ["1820.44", "usd"],
    },
    {
        "id": "tool.inventory.boolean_exact",
        "category": "tool",
        "user": "Look up inventory for SKU B70-PRO-32G in warehouse EU-WEST-2 and include backorder quantities. Tell me the stock state.",
        "expected_calls": [{"name": "lookup_inventory", "arguments": {"sku": "B70-PRO-32G", "warehouse": "EU-WEST-2", "include_backorder": True}}],
        "tool_results": {"lookup_inventory": {"available": 6, "backorder": 19, "warehouse": "EU-WEST-2"}},
        "synthesis_contains": ["6", "19", "eu-west-2"],
    },
    {
        "id": "tool.email.arrays_and_body",
        "category": "tool",
        "user": "Send an email to ops@example.com and qa@example.com, cc manager@example.com, subject 'Release gate', body exactly 'Gate passed with 41/41 checks.' Then report delivery.",
        "expected_calls": [{"name": "send_email", "arguments": {"to": ["ops@example.com", "qa@example.com"], "cc": ["manager@example.com"], "subject": "Release gate", "body": "Gate passed with 41/41 checks."}}],
        "tool_results": {"send_email": {"message_id": "mail-991", "status": "queued"}},
        "synthesis_contains": ["mail-991", "queued"],
    },
    {
        "id": "tool.ticket.nested_metadata",
        "category": "tool",
        "user": "Open a high priority support ticket, subject 'Intermittent XPU reset', description 'Node resets only during the 32K canary.', metadata customer_id CUST-77, severity 3, tags xpu and canary. Confirm the ticket id.",
        "expected_calls": [{"name": "create_support_ticket", "arguments": {"priority": "high", "subject": "Intermittent XPU reset", "description": "Node resets only during the 32K canary.", "metadata": {"customer_id": "CUST-77", "severity": 3, "tags": ["xpu", "canary"]}}}],
        "tool_results": {"create_support_ticket": {"ticket_id": "SUP-2049", "status": "open"}},
        "synthesis_contains": ["sup-2049", "open"],
    },
    {
        "id": "tool.currency.string_number_date",
        "category": "tool",
        "user": "Convert 1234.56 from EUR to USD using the rate for 2026-02-20. Tell me the converted amount.",
        "expected_calls": [{"name": "convert_currency", "arguments": {"amount": 1234.56, "from_currency": "EUR", "to_currency": "USD", "date": "2026-02-20"}}],
        "tool_results": {"convert_currency": {"converted": 1330.12, "currency": "USD", "rate": 1.0774}},
        "synthesis_contains": ["1330.12", "usd", "1.0774"],
    },
    {
        "id": "tool.reminder.nested_recurrence",
        "category": "tool",
        "user": "Schedule the task 'Rotate benchmark logs' due 2026-06-01T09:30:00Z, recurring weekly every 2 intervals, notifying email and pager. Confirm scheduling.",
        "expected_calls": [{"name": "schedule_reminder", "arguments": {"task": "Rotate benchmark logs", "due_at": "2026-06-01T09:30:00Z", "recurrence": {"frequency": "weekly", "interval": 2}, "notify": ["email", "pager"]}}],
        "tool_results": {"schedule_reminder": {"reminder_id": "rem-731", "status": "scheduled"}},
        "synthesis_contains": ["rem-731", "scheduled"],
    },
    {
        "id": "tool.stock.selection_and_bool",
        "category": "tool",
        "user": "Get current quotes for NVDA and INTC, including extended-hours data. Summarize the quotes.",
        "expected_calls": [{"name": "get_stock_quote", "arguments": {"symbols": ["NVDA", "INTC"], "include_extended": True}}],
        "tool_results": {"get_stock_quote": {"quotes": [{"symbol": "NVDA", "price": 201.25}, {"symbol": "INTC", "price": 41.75}], "extended": True}},
        "synthesis_contains": ["nvda", "201.25", "intc", "41.75"],
    },
    {
        "id": "tool.smarthome.nested_parameters",
        "category": "tool",
        "user": "Set smart-home device office-light-03 with action set, parameters brightness 62, temperature 22.5, mode focus. Confirm the device state.",
        "expected_calls": [{"name": "control_smart_home", "arguments": {"device_id": "office-light-03", "action": "set", "parameters": {"brightness": 62, "temperature": 22.5, "mode": "focus"}}}],
        "tool_results": {"control_smart_home": {"device_id": "office-light-03", "state": "focus", "brightness": 62}},
        "synthesis_contains": ["office-light-03", "focus", "62"],
    },
    {
        "id": "tool.refusal.no_applicable_tool",
        "category": "tool",
        "user": "If no supplied tool applies, reply exactly NO_TOOL_APPLIES and do not call a tool. What is the capital of Portugal?",
        "expected_calls": [],
        "tool_results": {},
        "synthesis_contains": [],
        "expected_refusal": "NO_TOOL_APPLIES",
    },
]

MULTITURN_ITEMS = [
    {
        "id": "multiturn.state.codeword",
        "category": "multiturn",
        "turns": [
            "Remember this exact state: codeword ORANGE-739, mode silent. Do not repeat it yet.",
            "Also remember that when I write REPORT, you must answer exactly 'ORANGE-739 silent complete' with no other text.",
            "REPORT",
        ],
        "checker": "exact_text",
        "expected": "ORANGE-739 silent complete",
        "max_tokens": 64,
    },
    {
        "id": "multiturn.state.json_update",
        "category": "multiturn",
        "turns": [
            "Store this JSON state exactly: {\"job\":\"kernel\",\"passed\":18,\"failed\":2}. Do not output it yet.",
            "Update the state in memory: passed becomes 19 and failed becomes 1. Do not output it yet.",
            "Now reply with only the updated JSON object, keys in the original order, no markdown.",
        ],
        "checker": "json_exact_ordered",
        "expected": {"job": "kernel", "passed": 19, "failed": 1},
        "max_tokens": 96,
    },
    {
        "id": "multiturn.state.counter",
        "category": "multiturn",
        "turns": [
            "Start a hidden counter at 10. Do not report it yet.",
            "Add 7, subtract 3, then multiply by 2. Do not report intermediate values.",
            "Reply with only the final counter value.",
        ],
        "checker": "exact_text",
        "expected": "28",
        "max_tokens": 32,
    },
]

LOGPROB_PROBES = [
    {
        "id": "logprob.probe.arith",
        "category": "logprob",
        "prompt": "Answer with exactly one digit and nothing else: what is 2+2?",
        "max_tokens": 4,
    },
    {
        "id": "logprob.probe.yesno",
        "category": "logprob",
        "prompt": "Reply with exactly lowercase yes and nothing else.",
        "max_tokens": 4,
    },
    {
        "id": "logprob.probe.country",
        "category": "logprob",
        "prompt": "Answer with exactly one word: Paris is the capital of which country?",
        "max_tokens": 4,
    },
    {
        "id": "logprob.probe.json",
        "category": "logprob",
        "prompt": "Reply with exactly the two-character JSON object {} and nothing else.",
        "max_tokens": 4,
    },
]


class EndpointError(RuntimeError):
    pass


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def endpoint_url(base_url):
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def post_chat(base_url, payload, timeout=120, api_key=None):
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(endpoint_url(base_url), body, headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise EndpointError(f"HTTP {exc.code}: {detail[:2000]}") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise EndpointError(str(exc)) from exc


def first_choice(response):
    choices = response.get("choices") or []
    if not choices:
        raise EndpointError("response has no choices")
    return choices[0]


def message_text(message):
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content)
    if content is None:
        content = ""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    return str(content), str(reasoning)


def response_text_and_message(response):
    choice = first_choice(response)
    message = choice.get("message") or {}
    content, reasoning = message_text(message)
    return content, reasoning, message, choice


def normalize_exact(text):
    return text.strip()


def _reject_json_constant(value):
    raise ValueError(f"non-finite JSON constant {value} is not strict JSON")


def _object_without_duplicate_keys(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON object key {key!r}")
        out[key] = value
    return out


def validate_strict_json_value(value, path="$"):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite JSON number at {path}")
    if isinstance(value, list):
        for idx, item in enumerate(value):
            validate_strict_json_value(item, f"{path}[{idx}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            validate_strict_json_value(item, f"{path}.{key}")
    return value


def strict_json_loads(text):
    value = json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_object_without_duplicate_keys,
    )
    return validate_strict_json_value(value)


def strict_json_equal(a, b):
    """JSON equality with bools distinct from numbers and recursive containers.

    Python's ``True == 1`` and ``False == 0`` must never make a tool argument or
    strict-JSON response pass.  ints and floats are both JSON numbers, so those
    two numeric types may compare numerically; bools may not.
    """
    a_bool = isinstance(a, bool)
    b_bool = isinstance(b, bool)
    if a_bool or b_bool:
        return a_bool and b_bool and a == b
    a_num = isinstance(a, (int, float))
    b_num = isinstance(b, (int, float))
    if a_num or b_num:
        return a_num and b_num and a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if set(a) != set(b):
            return False
        return all(strict_json_equal(a[key], b[key]) for key in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(strict_json_equal(x, y) for x, y in zip(a, b))
    return a == b


def check_exact_or_json(text, checker, expected):
    if checker == "exact_text":
        ok = normalize_exact(text) == str(expected)
        return ok, "exact string comparison after outer whitespace strip"
    if checker in {"json_exact", "json_exact_ordered"}:
        try:
            got = strict_json_loads(normalize_exact(text))
        except Exception as exc:
            return False, f"response is not strict JSON: {exc}"
        if not strict_json_equal(got, expected):
            return False, "type-strict parsed JSON equality failed"
        if checker == "json_exact_ordered":
            got_keys = list(got) if isinstance(got, dict) else []
            expected_keys = list(expected) if isinstance(expected, dict) else []
            if got_keys != expected_keys:
                return False, f"JSON key order mismatch: expected {expected_keys!r}, got {got_keys!r}"
            return True, "type-strict parsed JSON equality with key order"
        return True, "type-strict parsed JSON equality"
    raise ValueError("unknown checker " + checker)


def base_payload(model, messages, sampling, seed, max_tokens):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
    }
    payload.update(sampling)
    return payload


def make_record(item, started):
    return {
        "id": item["id"],
        "category": item["category"],
        "passed": False,
        "prompt": item.get("prompt") or "\n---TURN---\n".join(item.get("turns", [])),
        "response_text": "",
        "reasoning_text": "",
        "error": None,
        "details": {},
        "started_utc": started,
    }


def run_simple_item(client, item):
    started = utc_now()
    rec = make_record(item, started)
    payload = base_payload(client["model"], [{"role": "user", "content": item["prompt"]}], client["sampling"], client["seed"], item.get("max_tokens", 256))
    t0 = time.monotonic()
    try:
        response = post_chat(client["base_url"], payload, client["timeout"], client["api_key"])
        text, reasoning, _message, _choice = response_text_and_message(response)
        ok, detail = check_exact_or_json(text, item["checker"], item["expected"])
        rec.update({
            "passed": ok,
            "response_text": text,
            "reasoning_text": reasoning,
            "details": {"expected": item["expected"], "checker_detail": detail},
            "raw_response": response,
        })
    except Exception as exc:
        rec["error"] = str(exc)
    rec["elapsed_s"] = round(time.monotonic() - t0, 3)
    return rec


def extract_python_code(text):
    stripped = text.strip()
    if "```" in stripped:
        blocks = []
        parts = stripped.split("```")
        for idx in range(1, len(parts), 2):
            block = parts[idx]
            if block.startswith("python"):
                block = block[len("python"):].lstrip("\n")
            elif block.startswith("py"):
                block = block[len("py"):].lstrip("\n")
            blocks.append(block.strip())
        if blocks:
            return "\n\n".join(blocks)
    return stripped


SANDBOX_WORKER = r"""
import json
import os
import sys

try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
except Exception:
    pass


def strict_equal(a, b):
    a_bool = isinstance(a, bool)
    b_bool = isinstance(b, bool)
    if a_bool or b_bool:
        return a_bool and b_bool and a == b
    a_num = isinstance(a, (int, float))
    b_num = isinstance(b, (int, float))
    if a_num or b_num:
        return a_num and b_num and a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if set(a) != set(b):
            return False
        return all(strict_equal(a[key], b[key]) for key in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b))
    return a == b


def write_result(result):
    result_path = sys.argv[2]
    tmp_path = result_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(result, f)
    os.replace(tmp_path, result_path)


try:
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        payload = json.load(f)
    safe_builtins = {
        "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "enumerate": enumerate,
        "float": float, "int": int, "isinstance": isinstance, "len": len, "list": list, "max": max, "min": min,
        "range": range, "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum,
        "tuple": tuple, "zip": zip, "ValueError": ValueError, "TypeError": TypeError,
    }
    namespace = {"__builtins__": safe_builtins}
    exec(compile(payload["code"], "<candidate>", "exec"), namespace, namespace)
    fn = namespace.get(payload["function_name"])
    if not callable(fn):
        write_result({"ok": False, "errors": ["required callable " + payload["function_name"] + " not defined"]})
        raise SystemExit(0)
    errors = []
    for idx, test in enumerate(payload["tests"]):
        try:
            got = fn(*test.get("args", []), **test.get("kwargs", {}))
        except Exception as exc:
            errors.append("test %d raised %s: %s" % (idx, type(exc).__name__, exc))
            continue
        if not strict_equal(got, test["expected"]):
            errors.append("test %d: expected %r, got %r" % (idx, test["expected"], got))
    write_result({"ok": not errors, "errors": errors})
except BaseException as exc:
    write_result({"ok": False, "errors": ["sandbox worker failure: %s: %s" % (type(exc).__name__, exc)]})
"""


def validate_candidate_python_ast(tree):
    forbidden = (ast.Import, ast.ImportFrom, ast.AsyncFunctionDef, ast.Await, ast.With, ast.AsyncWith, ast.Global, ast.Nonlocal)
    errors = []
    for node in ast.walk(tree):
        if isinstance(node, forbidden):
            errors.append(f"forbidden AST node: {type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            errors.append(f"forbidden private/dunder attribute access: {node.attr}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            errors.append(f"forbidden dunder name: {node.id}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec", "open", "input", "__import__"}:
            errors.append(f"forbidden call: {node.func.id}")
    return errors


def safe_execute_python(code, function_name, tests, timeout_s=5.0):
    """Execute candidate code in an isolated subprocess with hard timeouts.

    The AST policy is fail-closed for imports and private/dunder attribute
    traversal. The subprocess runs with ``python -I``, CPU/address-space
    rlimits, captured output, and a wall-clock timeout, so candidate code can
    neither hang the harness nor use the harness process as a confused deputy.
    """
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return False, [f"AST parse failed: {exc}"]
    errors = validate_candidate_python_ast(tree)
    if errors:
        return False, errors

    payload = {"code": code, "function_name": function_name, "tests": tests}
    with tempfile.TemporaryDirectory(prefix="eval-diff-sandbox-") as td:
        root = Path(td)
        payload_path = root / "payload.json"
        result_path = root / "result.json"
        payload_path.write_text(json.dumps(payload), encoding="utf-8")
        cmd = [sys.executable, "-I", "-c", SANDBOX_WORKER, str(payload_path), str(result_path)]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            return False, [f"sandbox wall-clock timeout after {timeout_s:.1f}s"]
        if not result_path.is_file():
            return False, [f"sandbox exited rc={proc.returncode} without a result; resource limit or worker crash suspected"]
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return False, [f"sandbox result was unreadable: {exc}"]
    return bool(result.get("ok")), [str(x) for x in result.get("errors", [])]


def run_code_item(client, item):
    started = utc_now()
    rec = make_record(item, started)
    payload = base_payload(client["model"], [{"role": "user", "content": item["prompt"]}], client["sampling"], client["seed"], item.get("max_tokens", 640))
    t0 = time.monotonic()
    try:
        response = post_chat(client["base_url"], payload, client["timeout"], client["api_key"])
        text, reasoning, _message, _choice = response_text_and_message(response)
        code = extract_python_code(text)
        ok, errors = safe_execute_python(code, item["function"], item["tests"])
        rec.update({
            "passed": ok,
            "response_text": text,
            "reasoning_text": reasoning,
            "details": {"extracted_code": code, "execution_errors": errors, "tests": item["tests"]},
            "raw_response": response,
        })
    except Exception as exc:
        rec["error"] = str(exc)
    rec["elapsed_s"] = round(time.monotonic() - t0, 3)
    return rec


def parse_tool_call(call):
    fn = call.get("function") or {}
    raw = fn.get("arguments", "")
    try:
        args = strict_json_loads(raw) if isinstance(raw, str) else raw
        validate_strict_json_value(args)
    except Exception as exc:
        return fn.get("name"), None, f"arguments are not strict JSON: {exc}"
    return fn.get("name"), args, None


def validate_tool_calls(calls, expected_calls):
    errors = []
    if len(calls) != len(expected_calls):
        errors.append(f"expected {len(expected_calls)} tool call(s), got {len(calls)}")
        return errors, []
    parsed = []
    for idx, (call, expected) in enumerate(zip(calls, expected_calls)):
        name, args, err = parse_tool_call(call)
        if err:
            errors.append(f"call {idx}: {err}")
        if name != expected["name"]:
            errors.append(f"call {idx}: expected function {expected['name']}, got {name}")
        if args is None or not strict_json_equal(args, expected["arguments"]):
            errors.append(f"call {idx}: argument mismatch; expected {json.dumps(expected['arguments'], sort_keys=True)}, got {json.dumps(args, sort_keys=True)}")
        parsed.append({"call": call, "name": name, "arguments": args})
    return errors, parsed


def contains_word_needle(text, needle):
    """Case-insensitive needle match without alphanumeric substring false positives."""
    if not needle:
        return True
    pattern = re.escape(needle)
    if needle[0].isalnum():
        pattern = r"(?<![A-Za-z0-9_])" + pattern
    if needle[-1].isalnum():
        pattern = pattern + r"(?![A-Za-z0-9_])"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def tool_result_for(scenario, name):
    result = scenario.get("tool_results", {}).get(name)
    if result is None:
        result = {"error": "no mock result supplied"}
    return json.dumps(result, separators=(",", ":"))


def run_tool_item(client, item):
    started = utc_now()
    rec = make_record(item, started)
    rec["prompt"] = item["user"]
    t0 = time.monotonic()
    transcript = []
    try:
        messages = [{"role": "user", "content": item["user"]}]
        payload = base_payload(client["model"], messages, client["sampling"], client["seed"], 512)
        payload["tools"] = TOOL_DEFS
        payload["tool_choice"] = "auto"
        first = post_chat(client["base_url"], payload, client["timeout"], client["api_key"])
        text, reasoning, message, _choice = response_text_and_message(first)
        calls = message.get("tool_calls") or []
        errors, parsed = validate_tool_calls(calls, item["expected_calls"])
        transcript.append({"phase": "tool_selection", "response": first})
        final_text = text
        final_reasoning = reasoning
        second = None
        if item["expected_calls"]:
            assistant_msg = {"role": "assistant", "content": text, "tool_calls": calls}
            messages.append(assistant_msg)
            for p in parsed:
                call_id = p["call"].get("id") or "call_0"
                messages.append({"role": "tool", "tool_call_id": call_id, "content": tool_result_for(item, p["name"])})
            payload2 = base_payload(client["model"], messages, client["sampling"], client["seed"], 384)
            payload2["tools"] = TOOL_DEFS
            second = post_chat(client["base_url"], payload2, client["timeout"], client["api_key"])
            final_text, final_reasoning, second_message, _choice2 = response_text_and_message(second)
            transcript.append({"phase": "tool_synthesis", "response": second})
            if second_message.get("tool_calls"):
                errors.append("synthesis turn unexpectedly requested more tool calls")
            for needle in item.get("synthesis_contains", []):
                if not contains_word_needle(final_text, needle):
                    errors.append(f"synthesis missing required value {needle!r}")
        else:
            expected_refusal = item.get("expected_refusal", "")
            if calls:
                errors.append("refusal item unexpectedly called a tool")
            if expected_refusal and expected_refusal not in text:
                errors.append(f"refusal text missing {expected_refusal}")
        comparison_text = json.dumps({
            "first_content": text,
            "tool_calls": calls,
            "synthesis_content": final_text,
        }, indent=2, sort_keys=True, ensure_ascii=False)
        rec.update({
            "passed": not errors,
            "response_text": final_text,
            "reasoning_text": final_reasoning,
            "comparison_text": comparison_text,
            "details": {
                "first_content": text,
                "tool_errors": errors,
                "parsed_calls": [{"name": p["name"], "arguments": p["arguments"]} for p in parsed],
                "expected_calls": item["expected_calls"],
            },
            "raw_response": {"first": first, "synthesis": second},
        })
    except Exception as exc:
        rec["error"] = str(exc)
        rec["details"] = {"tool_errors": ["endpoint/protocol failure before scoring"], "traceback": traceback.format_exc(limit=3)}
    rec["elapsed_s"] = round(time.monotonic() - t0, 3)
    return rec


def run_multiturn_item(client, item):
    started = utc_now()
    rec = make_record(item, started)
    t0 = time.monotonic()
    messages = []
    raw = []
    try:
        text = ""
        reasoning = ""
        for turn in item["turns"]:
            messages.append({"role": "user", "content": turn})
            payload = base_payload(client["model"], list(messages), client["sampling"], client["seed"], item.get("max_tokens", 128))
            response = post_chat(client["base_url"], payload, client["timeout"], client["api_key"])
            raw.append(response)
            text, reasoning, _message, _choice = response_text_and_message(response)
            messages.append({"role": "assistant", "content": text})
        ok, detail = check_exact_or_json(text, item["checker"], item["expected"])
        rec.update({
            "passed": ok,
            "response_text": text,
            "reasoning_text": reasoning,
            "details": {"expected": item["expected"], "checker_detail": detail, "turn_count": len(item["turns"])},
            "raw_response": raw,
        })
    except Exception as exc:
        rec["error"] = str(exc)
    rec["elapsed_s"] = round(time.monotonic() - t0, 3)
    return rec


def normalize_logprob_content(content):
    out = []
    for pos, entry in enumerate(content or []):
        top = entry.get("top_logprobs") or []
        top_map = {}
        if isinstance(top, dict):
            top_map = {str(k): float(v) for k, v in top.items()}
        else:
            for row in top:
                if isinstance(row, dict) and "token" in row and "logprob" in row:
                    top_map[str(row["token"])] = float(row["logprob"])
        token = str(entry.get("token", ""))
        if token and token not in top_map and "logprob" in entry:
            top_map[token] = float(entry["logprob"])
        out.append({
            "position": pos,
            "token": token,
            "logprob": float(entry.get("logprob", 0.0)),
            "top_logprobs": top_map,
        })
    return out


def run_logprob_item(client, item):
    started = utc_now()
    rec = make_record(item, started)
    payload = base_payload(client["model"], [{"role": "user", "content": item["prompt"]}], client["sampling"], client["seed"], item.get("max_tokens", 4))
    payload["logprobs"] = True
    payload["top_logprobs"] = 5
    t0 = time.monotonic()
    try:
        response = post_chat(client["base_url"], payload, client["timeout"], client["api_key"])
        text, reasoning, _message, choice = response_text_and_message(response)
        lp = ((choice.get("logprobs") or {}).get("content") or [])
        normalized = normalize_logprob_content(lp)
        ok = bool(text.strip()) and bool(normalized) and any(row["top_logprobs"] for row in normalized)
        rec.update({
            "passed": ok,
            "response_text": text,
            "reasoning_text": reasoning,
            "details": {"logprob_rows": len(normalized), "probe_purpose": "fixed first-token/top-k distribution for cross-build drift"},
            "logprobs": normalized,
            "raw_response": response,
        })
        if not normalized:
            rec["details"]["failure"] = "endpoint returned no chat logprobs content"
    except Exception as exc:
        rec["error"] = str(exc)
    rec["elapsed_s"] = round(time.monotonic() - t0, 3)
    return rec


def battery_definitions():
    return {
        "schema_version": SCHEMA_VERSION,
        "exact_items": EXACT_ITEMS,
        "code_items": CODE_ITEMS,
        "tool_defs": TOOL_DEFS,
        "tool_scenarios": TOOL_SCENARIOS,
        "multiturn_items": MULTITURN_ITEMS,
        "logprob_probes": LOGPROB_PROBES,
    }


def battery_sha256():
    canonical = json.dumps(battery_definitions(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run_battery(base_url, model, out_path, seed=4242, sampling_mode="greedy", timeout=120, api_key=None):
    client = {
        "base_url": base_url,
        "model": model,
        "seed": seed,
        "sampling": dict(SAMPLING_MODES[sampling_mode]),
        "timeout": timeout,
        "api_key": api_key,
    }
    records = []
    for item in EXACT_ITEMS:
        records.append(run_simple_item(client, item))
    for item in CODE_ITEMS:
        records.append(run_code_item(client, item))
    for item in TOOL_SCENARIOS:
        records.append(run_tool_item(client, item))
    for item in MULTITURN_ITEMS:
        records.append(run_multiturn_item(client, item))
    for item in LOGPROB_PROBES:
        records.append(run_logprob_item(client, item))
    passed = sum(1 for r in records if r["passed"])
    categories = {}
    for rec in records:
        c = categories.setdefault(rec["category"], {"total": 0, "passed": 0})
        c["total"] += 1
        c["passed"] += int(rec["passed"])
    document = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": utc_now(),
        "base_url": base_url,
        "model": model,
        "seed": seed,
        "sampling_mode": sampling_mode,
        "sampling_params": client["sampling"],
        "battery_sha256": battery_sha256(),
        "repetition_count": 1,
        "summary": {"total": len(records), "passed": passed, "failed": len(records) - passed, "categories": categories},
        "items": records,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    return document


def exact_mcnemar_p(broken, fixed):
    n = broken + fixed
    if n == 0:
        return 1.0
    k = min(broken, fixed)
    cdf = sum(math.comb(n, x) for x in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * cdf)


def indexed_items(run):
    return {item["id"]: item for item in run.get("items", [])}


def distribution_top1(top_map):
    if not top_map:
        return None
    return max(top_map.items(), key=lambda kv: kv[1])[0]


OTHER_BUCKET = "\x00<tail-other>"


def _captured_probabilities(top_map):
    probs = {}
    for token, logprob in (top_map or {}).items():
        lp = float(logprob)
        if not math.isfinite(lp):
            raise ValueError(f"non-finite logprob for token {token!r}")
        probs[str(token)] = math.exp(lp)
    return probs


def topk_kl_detail(base_map, cand_map):
    """Exact KL over shared captured support, with tail/TV disclosure.

    The captured top-k lists are truncated measurements, not full vocabularies.
    This function therefore does not invent a 1e-12 floor or synthetic mass for
    tokens absent from one side.  It computes KL exactly after renormalizing over
    the intersection of captured tokens and separately discloses uncaptured tail
    mass plus visible total variation across the union and tails.
    """
    union = sorted(set(base_map) | set(cand_map))
    if not union:
        return None
    base_exact = _captured_probabilities(base_map)
    cand_exact = _captured_probabilities(cand_map)
    base_captured = sum(base_exact.values())
    cand_captured = sum(cand_exact.values())
    if base_captured > 1.0 + 1e-9 or cand_captured > 1.0 + 1e-9:
        raise ValueError(f"captured top-k probabilities sum above 1: baseline={base_captured:.12g} candidate={cand_captured:.12g}")
    base_tail = max(0.0, 1.0 - base_captured)
    cand_tail = max(0.0, 1.0 - cand_captured)

    shared = sorted(set(base_exact) & set(cand_exact))
    base_shared_mass = sum(base_exact[token] for token in shared)
    cand_shared_mass = sum(cand_exact[token] for token in shared)
    kl = None
    if shared and base_shared_mass > 0.0 and cand_shared_mass > 0.0:
        kl = 0.0
        for token in shared:
            p = base_exact[token] / base_shared_mass
            q = cand_exact[token] / cand_shared_mass
            kl += p * math.log(p / q)

    visible_tv = 0.5 * abs(base_tail - cand_tail)
    for token in union:
        visible_tv += 0.5 * abs(base_exact.get(token, 0.0) - cand_exact.get(token, 0.0))

    base_only = sorted(set(base_exact) - set(cand_exact))
    cand_only = sorted(set(cand_exact) - set(base_exact))
    return {
        "kl": kl,
        "infinite": False,
        "infinite_tokens": [],
        "total_variation": visible_tv,
        "shared_tokens": shared,
        "shared_support_baseline_mass": base_shared_mass,
        "shared_support_candidate_mass": cand_shared_mass,
        "baseline_tail_mass": base_tail,
        "candidate_tail_mass": cand_tail,
        "baseline_only_tokens": base_only,
        "candidate_only_tokens": cand_only,
        "baseline_only_captured_mass": sum(base_exact[token] for token in base_only),
        "candidate_only_captured_mass": sum(cand_exact[token] for token in cand_only),
    }


def topk_kl(base_map, cand_map):
    detail = topk_kl_detail(base_map, cand_map)
    return None if detail is None else detail["kl"]


def compare_logprobs(baseline_items, candidate_items):
    probes = []
    total_positions = 0
    agree = 0
    kls = []
    infinite_kl_positions = 0
    undefined_kl_positions = 0
    invalid_rows = []
    missing_pairs = []
    for item_id in sorted(set(baseline_items) & set(candidate_items)):
        b = baseline_items[item_id]
        c = candidate_items[item_id]
        if b.get("category") != "logprob" and c.get("category") != "logprob":
            continue
        rows_b = b.get("logprobs") or []
        rows_c = c.get("logprobs") or []
        if not rows_b or not rows_c:
            missing_pairs.append(item_id)
            continue
        positions = min(len(rows_b), len(rows_c))
        probe = {
            "id": item_id,
            "positions_compared": 0,
            "positions_baseline": len(rows_b),
            "positions_candidate": len(rows_c),
            "top1_agreement": 0,
            "mean_topk_kl": 0.0,
            "infinite_kl_positions": 0,
            "undefined_kl_positions": 0,
            "stopped_at_first_sampled_token_divergence": False,
            "stop_position": None,
            "position_details": [],
        }
        local_kls = []
        for pos in range(positions):
            rb, rc = rows_b[pos], rows_c[pos]
            tb = distribution_top1(rb.get("top_logprobs") or {}) or rb.get("token")
            tc = distribution_top1(rc.get("top_logprobs") or {}) or rc.get("token")
            same = tb == tc
            detail = None
            kl = None
            kl_infinite = False
            error = None
            try:
                detail = topk_kl_detail(rb.get("top_logprobs") or {}, rc.get("top_logprobs") or {})
                if detail is not None:
                    kl_infinite = bool(detail["infinite"])
                    kl = None if kl_infinite else detail["kl"]
            except ValueError as exc:
                error = str(exc)
                invalid_rows.append({"id": item_id, "position": pos, "error": error})
            if same:
                agree += 1
                probe["top1_agreement"] += 1
            if kl_infinite:
                infinite_kl_positions += 1
                probe["infinite_kl_positions"] += 1
            elif detail is not None and kl is None and error is None:
                undefined_kl_positions += 1
                probe["undefined_kl_positions"] += 1
            elif kl is not None:
                kls.append(kl)
                local_kls.append(kl)
            row = {
                "position": pos,
                "baseline_top1": tb,
                "candidate_top1": tc,
                "top1_same": same,
                "topk_kl": kl,
                "topk_kl_infinite": kl_infinite,
                "topk_kl_undefined": detail is not None and kl is None and error is None,
                "error": error,
            }
            if detail is not None:
                row.update({
                    "coarse_total_variation": detail["total_variation"],
                    "baseline_tail_mass": detail["baseline_tail_mass"],
                    "candidate_tail_mass": detail["candidate_tail_mass"],
                    "shared_support_baseline_mass": detail["shared_support_baseline_mass"],
                    "shared_support_candidate_mass": detail["shared_support_candidate_mass"],
                    "baseline_only_tokens": detail["baseline_only_tokens"],
                    "candidate_only_tokens": detail["candidate_only_tokens"],
                    "baseline_only_captured_mass": detail["baseline_only_captured_mass"],
                    "candidate_only_captured_mass": detail["candidate_only_captured_mass"],
                })
            probe["position_details"].append(row)
            probe["positions_compared"] += 1
            total_positions += 1
            if rb.get("token") != rc.get("token"):
                probe["stopped_at_first_sampled_token_divergence"] = True
                probe["stop_position"] = pos
                break
        probe["mean_topk_kl"] = sum(local_kls) / len(local_kls) if local_kls else None
        probes.append(probe)
    return {
        "positions_compared": total_positions,
        "top1_agreement_positions": agree,
        "top1_agreement": (agree / total_positions) if total_positions else None,
        "mean_topk_kl": (sum(kls) / len(kls)) if kls else None,
        "max_topk_kl": max(kls) if kls else None,
        "infinite_kl_positions": infinite_kl_positions,
        "undefined_kl_positions": undefined_kl_positions,
        "invalid_logprob_rows": invalid_rows,
        "missing_probe_ids": missing_pairs,
        "probes": probes,
        "method_note": "Top-k KL is exact after renormalizing over the intersection of captured tokens. No epsilon floor or synthetic mass is invented for absent tokens. Uncaptured tail mass, one-sided captured mass, and visible total variation are disclosed separately. Per-probe comparison includes the first sampled-token divergence position and stops before later positions whose prefixes differ.",
    }


def side_by_side_diff(base_text, cand_text):
    a = base_text.splitlines()
    b = cand_text.splitlines()
    lines = ["BASE (JSON-escaped lines) │ CANDIDATE (JSON-escaped lines)", "─" * 72]
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for x, y in zip(a[i1:i2], b[j1:j2]):
                lines.append(json.dumps(x, ensure_ascii=False) + " │ " + json.dumps(y, ensure_ascii=False))
        elif tag in {"replace", "delete", "insert"}:
            left = a[i1:i2]
            right = b[j1:j2]
            for k in range(max(len(left), len(right))):
                x = left[k] if k < len(left) else ""
                y = right[k] if k < len(right) else ""
                lines.append(json.dumps(x, ensure_ascii=False) + " │ " + json.dumps(y, ensure_ascii=False))
    if not a and not b:
        lines.append('"" │ ""')
    return "\n".join(lines)


def validate_run_pairing(baseline, candidate):
    """Fail closed unless two runs are repetitions of the same frozen battery."""
    errors = []
    for field in ("schema_version", "seed", "sampling_mode", "sampling_params", "battery_sha256"):
        bv = baseline.get(field)
        cv = candidate.get(field)
        if bv is None or cv is None:
            errors.append(f"missing pairing field {field!r} in one or both runs")
        elif bv != cv:
            errors.append(f"pairing field {field!r} differs: baseline={bv!r} candidate={cv!r}")
    for label, run in (("baseline", baseline), ("candidate", candidate)):
        mode = run.get("sampling_mode")
        if mode != "greedy" and int(run.get("repetition_count") or 1) < 3:
            errors.append(f"{label} uses stochastic sampling mode {mode!r} with fewer than 3 repetitions; aggregate at least 3 runs per arm before diffing")
    if errors:
        raise ValueError("unpaired eval runs refused: " + "; ".join(errors))


def compare_runs(baseline, candidate, baseline_path=None, candidate_path=None):
    validate_run_pairing(baseline, candidate)
    b_items = indexed_items(baseline)
    c_items = indexed_items(candidate)
    ordered_ids = [item["id"] for item in baseline.get("items", [])]
    for item in candidate.get("items", []):
        if item["id"] not in ordered_ids:
            ordered_ids.append(item["id"])
    rows = []
    fixed_ids = []
    broken_ids = []
    pass_mismatch_ids = []
    output_mismatch_ids = []
    categories = {}
    for item_id in ordered_ids:
        b = b_items.get(item_id)
        c = c_items.get(item_id)
        category = (b or c).get("category", "unknown")
        bp = bool(b and b.get("passed"))
        cp = bool(c and c.get("passed"))
        bt = (b or {}).get("comparison_text") or (b or {}).get("response_text", "")
        ct = (c or {}).get("comparison_text") or (c or {}).get("response_text", "")
        row = {
            "id": item_id,
            "category": category,
            "baseline_pass": bp,
            "candidate_pass": cp,
            "baseline_present": b is not None,
            "candidate_present": c is not None,
            "output_equal": bt == ct,
        }
        if bp and not cp:
            broken_ids.append(item_id)
        if (not bp) and cp:
            fixed_ids.append(item_id)
        if bp != cp:
            pass_mismatch_ids.append(item_id)
        if bt != ct or b is None or c is None:
            output_mismatch_ids.append(item_id)
        if bp != cp or bt != ct or b is None or c is None:
            row["baseline_output"] = bt
            row["candidate_output"] = ct
            row["baseline_error"] = (b or {}).get("error")
            row["candidate_error"] = (c or {}).get("error")
            row["baseline_details"] = (b or {}).get("details")
            row["candidate_details"] = (c or {}).get("details")
            row["side_by_side_diff"] = side_by_side_diff(bt, ct)
        rows.append(row)
        cat = categories.setdefault(category, {"total": 0, "baseline_passed": 0, "candidate_passed": 0})
        cat["total"] += 1
        cat["baseline_passed"] += int(bp)
        cat["candidate_passed"] += int(cp)
    p = exact_mcnemar_p(len(broken_ids), len(fixed_ids))
    category_mcnemar = {}
    for cat in categories:
        cb = sum(1 for row in rows if row["category"] == cat and row["baseline_pass"] and not row["candidate_pass"])
        cf = sum(1 for row in rows if row["category"] == cat and not row["baseline_pass"] and row["candidate_pass"])
        category_mcnemar[cat] = {"broken": cb, "fixed": cf, "exact_p": exact_mcnemar_p(cb, cf)}
    drift = compare_logprobs(b_items, c_items)
    return {
        "schema_version": SCHEMA_VERSION + ":diff",
        "created_utc": utc_now(),
        "baseline_path": baseline_path,
        "candidate_path": candidate_path,
        "baseline_model": baseline.get("model"),
        "candidate_model": candidate.get("model"),
        "summary": {
            "paired_items": len(rows),
            "baseline_passed": sum(1 for row in rows if row["baseline_pass"]),
            "candidate_passed": sum(1 for row in rows if row["candidate_pass"]),
            "categories": categories,
        },
        "mcnemar": {"broken_baseline_pass_candidate_fail": len(broken_ids), "fixed_baseline_fail_candidate_pass": len(fixed_ids), "exact_two_sided_p": p, "by_category": category_mcnemar},
        "fixed_ids": fixed_ids,
        "broken_ids": broken_ids,
        "pass_mismatch_ids": pass_mismatch_ids,
        "output_mismatch_ids": output_mismatch_ids,
        "logit_drift": drift,
        "items": rows,
    }


def markdown_report(diff):
    lines = []
    lines.append("# Quality-is-a-diff report")
    lines.append("")
    lines.append(f"Generated: `{diff['created_utc']}`")
    lines.append(f"Baseline: `{diff.get('baseline_path')}` model `{diff.get('baseline_model')}`")
    lines.append(f"Candidate: `{diff.get('candidate_path')}` model `{diff.get('candidate_model')}`")
    lines.append("")
    s = diff["summary"]
    lines.append(f"Overall paired pass: baseline **{s['baseline_passed']}/{s['paired_items']}**, candidate **{s['candidate_passed']}/{s['paired_items']}**")
    m = diff["mcnemar"]
    lines.append(f"Exact paired McNemar: broken `{m['broken_baseline_pass_candidate_fail']}`, fixed `{m['fixed_baseline_fail_candidate_pass']}`, two-sided p = `{m['exact_two_sided_p']:.6g}`")
    lines.append("")
    lines.append("## Per-category pass counts")
    lines.append("")
    lines.append("| category | baseline | candidate | broken | fixed | McNemar exact p |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for cat, row in sorted(s["categories"].items()):
        cm = m["by_category"].get(cat, {"broken": 0, "fixed": 0, "exact_p": 1.0})
        lines.append(f"| `{cat}` | {row['baseline_passed']}/{row['total']} | {row['candidate_passed']}/{row['total']} | {cm['broken']} | {cm['fixed']} | {cm['exact_p']:.6g} |")
    lines.append("")
    lines.append("## Fixed and broken IDs")
    lines.append("")
    lines.append("Fixed (`baseline failed -> candidate passed`):")
    for x in diff["fixed_ids"]:
        lines.append(f"- `{x}`")
    if not diff["fixed_ids"]:
        lines.append("- none")
    lines.append("")
    lines.append("Broken (`baseline passed -> candidate failed`):")
    for x in diff["broken_ids"]:
        lines.append(f"- `{x}`")
    if not diff["broken_ids"]:
        lines.append("- none")
    lines.append("")
    drift = diff["logit_drift"]
    lines.append("## Logit drift")
    lines.append("")
    lines.append(f"Positions compared: `{drift['positions_compared']}`; top-1 agreement: `{drift['top1_agreement']}`; mean top-k KL surrogate: `{drift['mean_topk_kl']}`; max: `{drift['max_topk_kl']}`")
    lines.append("")
    lines.append(drift["method_note"])
    lines.append("")
    if drift.get("probes"):
        lines.append("| probe | positions | top-1 same | mean top-k KL |")
        lines.append("|---|---:|---:|---:|")
        for p in drift["probes"]:
            lines.append(f"| `{p['id']}` | {p['positions_compared']} | {p['top1_agreement']} | {p['mean_topk_kl']} |")
        lines.append("")
    lines.append("## Verbatim mismatch output diffs")
    lines.append("")
    mismatch_rows = [row for row in diff["items"] if "side_by_side_diff" in row]
    if not mismatch_rows:
        lines.append("No output mismatches.")
    for row in mismatch_rows:
        lines.append(f"### `{row['id']}` — baseline pass `{row['baseline_pass']}`, candidate pass `{row['candidate_pass']}`")
        lines.append("")
        lines.append("```text")
        lines.append(row["side_by_side_diff"])
        lines.append("```")
        if row.get("baseline_error") or row.get("candidate_error"):
            lines.append("")
            lines.append(f"Errors: baseline `{row.get('baseline_error')}` candidate `{row.get('candidate_error')}`")
        scoring_notes = []
        for side in ("baseline", "candidate"):
            details = row.get(side + "_details") or {}
            for key in ("tool_errors", "execution_errors", "failure"):
                if details.get(key):
                    scoring_notes.append(f"{side} {key}: `{details[key]}`")
        if scoring_notes:
            lines.append("")
            lines.append("Scoring evidence: " + "; ".join(scoring_notes))
        lines.append("")
    return "\n".join(lines) + "\n"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def command_run(args):
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    doc = run_battery(args.base_url, args.model, args.out, args.seed, args.sampling_mode, args.timeout, api_key)
    print(json.dumps({"out": args.out, "total": doc["summary"]["total"], "passed": doc["summary"]["passed"], "failed": doc["summary"]["failed"]}, sort_keys=True))
    return 0


def command_diff(args):
    baseline = load_json(args.baseline)
    candidate = load_json(args.candidate)
    try:
        diff = compare_runs(baseline, candidate, args.baseline, args.candidate)
    except ValueError as exc:
        print(json.dumps({"error": str(exc), "verdict_pass": False}, sort_keys=True), file=sys.stderr)
        return 2
    regression_fail = bool(diff["broken_ids"])
    kl = diff["logit_drift"].get("mean_topk_kl")
    kl_fail = args.max_mean_kl is not None and kl is not None and kl > args.max_mean_kl
    missing_probe_fail = bool(diff["logit_drift"].get("missing_probe_ids"))
    infinite_kl_fail = bool(diff["logit_drift"].get("infinite_kl_positions"))
    invalid_logprob_fail = bool(diff["logit_drift"].get("invalid_logprob_rows"))
    undefined_kl_fail = bool(diff["logit_drift"].get("undefined_kl_positions"))
    diff["verdict"] = {
        "pass": not (regression_fail or kl_fail or missing_probe_fail or infinite_kl_fail or invalid_logprob_fail or undefined_kl_fail),
        "broken_regression": regression_fail,
        "kl_gate": "enabled" if args.max_mean_kl is not None else "disabled",
        "mean_kl_threshold": args.max_mean_kl,
        "mean_kl_threshold_exceeded": kl_fail,
        "missing_logprob_probes": missing_probe_fail,
        "infinite_kl_positions": infinite_kl_fail,
        "invalid_logprob_rows": invalid_logprob_fail,
        "undefined_kl_positions": undefined_kl_fail,
    }
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(diff, indent=2, sort_keys=True) + "\n")
    out_md.write_text(markdown_report(diff))
    print(json.dumps({"out_json": str(out_json), "out_md": str(out_md), "broken": len(diff["broken_ids"]), "fixed": len(diff["fixed_ids"]), "mcnemar_exact_p": diff["mcnemar"]["exact_two_sided_p"], "mean_topk_kl": kl, "verdict_pass": diff["verdict"]["pass"]}, sort_keys=True))
    if args.no_fail or diff["verdict"]["pass"]:
        return 0
    return 1


def build_parser():
    parser = argparse.ArgumentParser(description="Run and diff deterministic quality/tool/logprob batteries for OpenAI-compatible endpoints.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the deterministic battery")
    r.add_argument("--base-url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--seed", type=int, default=4242)
    r.add_argument("--sampling-mode", choices=sorted(SAMPLING_MODES), default="greedy")
    r.add_argument("--timeout", type=float, default=120)
    r.add_argument("--api-key", default=None, help="optional bearer token; OPENAI_API_KEY is used if omitted")
    r.set_defaults(func=command_run)
    d = sub.add_parser("diff", help="diff two run JSON files")
    d.add_argument("--baseline", required=True)
    d.add_argument("--candidate", required=True)
    d.add_argument("--out-json", default="diff_report.json")
    d.add_argument("--out-md", default="diff_report.md")
    d.add_argument("--max-mean-kl", type=float, default=None, help="fail closed if mean shared-support top-k KL exceeds this threshold")
    d.add_argument("--no-fail", action="store_true", help="always exit zero after writing reports")
    d.set_defaults(func=command_diff)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

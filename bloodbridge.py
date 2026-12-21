"""
BloodBridge AI - Blood Donor Matching Agent with Hospital Approval

Flow:
  1. A hospital sends an urgent blood request (plain text).
  2. Gemini reads it and pulls out the details.
       -> CHECKPOINT 1: staff confirms or edits the details.
  3. The agent uses tools to find compatible, eligible donors.
  4. The code re-checks every donor the agent picked (safety net).
  5. Gemini drafts a message for each donor.
       -> CHECKPOINT 2: staff approves, edits or rejects each donor.
  6. Only approved messages are "sent" (saved to outbox.json).
     Every decision is saved to audit_log.json.

Run:
  py bloodbridge.py
"""

from __future__ import annotations

import csv
import json
import os
from datetime import date, datetime
from typing import Any

from gemini_client import (
    MAIN_MODEL,
    SMALL_MODEL,
    _extract_json,
    chat_json,
    prompt_choice_or_custom,
    prompt_user,
    run_tool_loop,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DONORS_FILE = os.path.join(BASE_DIR, "donors.csv")
OUTBOX_FILE = os.path.join(BASE_DIR, "outbox.json")
AUDIT_FILE = os.path.join(BASE_DIR, "audit_log.json")

MIN_GAP_DAYS = 90  # whole blood donors must wait at least 90 days between donations

BLOOD_GROUPS = ["O-", "O+", "A-", "A+", "B-", "B+", "AB-", "AB+"]

# recipient group -> donor groups that can safely give red cells to them
COMPATIBLE_DONORS: dict[str, list[str]] = {
    "O-": ["O-"],
    "O+": ["O+", "O-"],
    "A-": ["A-", "O-"],
    "A+": ["A+", "A-", "O+", "O-"],
    "B-": ["B-", "O-"],
    "B+": ["B+", "B-", "O+", "O-"],
    "AB-": ["AB-", "A-", "B-", "O-"],
    "AB+": ["AB+", "AB-", "A+", "A-", "B+", "B-", "O+", "O-"],
}

EXAMPLES: list[tuple[str, str]] = [
    (
        "Critical: 3 units O-negative, accident case, Coimbatore",
        "Urgent from City General Hospital, Coimbatore. We need 3 units of O negative "
        "blood for a road accident patient in emergency. Critical, please help asap.",
    ),
    (
        "Planned surgery: 2 units B+, Coimbatore",
        "Sunrise Multispeciality Hospital in Coimbatore needs 2 units of B+ blood for "
        "a scheduled surgery tomorrow morning.",
    ),
    (
        "ICU patient: 2 units AB-, Chennai (high priority)",
        "Lakeview Hospital Chennai requires 2 units of AB negative for an ICU patient. "
        "High priority.",
    ),
]


# --- DONOR DATA -------------------------------------------------------------
def load_donors() -> list[dict[str, str]]:
    with open(DONORS_FILE, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def normalize_group(text: str) -> str:
    """Turn things like 'O negative', 'b+ve', 'AB POS' into 'O-', 'B+', 'AB+'."""
    t = text.upper().replace(" ", "")
    t = t.replace("POSITIVE", "+").replace("NEGATIVE", "-")
    t = t.replace("POS", "+").replace("NEG", "-").replace("VE", "")
    return t


def days_since(day: str) -> int:
    return (date.today() - date.fromisoformat(day)).days


def eligibility(donor: dict[str, str]) -> tuple[bool, str]:
    if donor["available"].strip().lower() != "yes":
        return False, "marked as unavailable"
    gap = days_since(donor["last_donation"])
    if gap < MIN_GAP_DAYS:
        return False, f"donated {gap} days ago (needs {MIN_GAP_DAYS})"
    return True, f"last donated {gap} days ago"


# --- TOOLS THE AGENT CAN CALL ----------------------------------------------
def get_compatible_groups(recipient_group: str) -> str:
    """Return the donor blood groups that can safely give blood to the given recipient blood group (e.g. 'A+')."""
    group = normalize_group(recipient_group)
    if group not in COMPATIBLE_DONORS:
        return f"Unknown blood group: {recipient_group}"
    return ", ".join(COMPATIBLE_DONORS[group])


def search_donors(city: str, blood_groups: str) -> str:
    """Find donors in a city whose blood group is in a comma separated list (e.g. 'O-, O+'). Returns a JSON list with an 'eligible' flag for each donor."""
    wanted = {normalize_group(g) for g in blood_groups.split(",") if g.strip()}
    rows = []
    for d in load_donors():
        if d["city"].strip().lower() != city.strip().lower() or d["blood_group"] not in wanted:
            continue
        ok, note = eligibility(d)
        rows.append({
            "donor_id": d["donor_id"],
            "name": d["name"],
            "blood_group": d["blood_group"],
            "days_since_last_donation": days_since(d["last_donation"]),
            "eligible": ok,
            "note": note,
        })
    return json.dumps(rows) if rows else f"No donors found in {city} for groups {blood_groups}."


def check_eligibility(donor_id: str) -> str:
    """Check whether one donor can donate today (90 day gap rule and availability)."""
    for d in load_donors():
        if d["donor_id"] == donor_id.strip().upper():
            ok, note = eligibility(d)
            return f"{donor_id}: {'ELIGIBLE' if ok else 'NOT ELIGIBLE'} - {note}"
    return f"No donor with id {donor_id}"


MATCH_TOOLS = {
    "get_compatible_groups": get_compatible_groups,
    "search_donors": search_donors,
    "check_eligibility": check_eligibility,
}


# --- INPUT HELPERS ------------------------------------------------------------
def read_line(label: str) -> str | None:
    """Read a line (empty is allowed). Returns None if input is closed."""
    try:
        return input(label).strip()
    except (EOFError, KeyboardInterrupt):
        return None


def ask_choice(label: str, options: set[str]) -> str | None:
    while True:
        ans = read_line(label)
        if ans is None:
            return None
        ans = ans.lower()[:1]
        if ans in options:
            return ans
        print(f"  Please type one of: {', '.join(sorted(o.upper() for o in options))}")


def append_json(path: str, entry: dict[str, Any]) -> None:
    data: list[Any] = []
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            data = []
    data.append(entry)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# --- STEP 1: READ THE REQUEST ---------------------------------------------------
REQUEST_SCHEMA = {
    "type": "object",
    "properties": {
        "hospital": {"type": "string"},
        "city": {"type": "string"},
        "blood_group": {"type": "string", "enum": BLOOD_GROUPS},
        "units": {"type": "integer"},
        "urgency": {"type": "string", "enum": ["critical", "high", "normal"]},
        "note": {"type": "string"},
    },
    "required": ["hospital", "city", "blood_group", "units", "urgency", "note"],
}


def parse_request(raw: str) -> dict[str, Any]:
    prompt = (
        "Extract the blood request details from this message. "
        "If units are not mentioned use 1. If urgency is unclear use 'high'. "
        "'note' is a short reason for the request (e.g. 'accident case').\n\n"
        f"Message: {raw}"
    )
    data = chat_json(prompt, model=SMALL_MODEL, schema=REQUEST_SCHEMA)
    if not isinstance(data, dict):
        data = {}
    return {
        "hospital": str(data.get("hospital", "")).strip(),
        "city": str(data.get("city", "")).strip(),
        "blood_group": normalize_group(str(data.get("blood_group", ""))),
        "units": max(1, int(data.get("units", 1) or 1)),
        "urgency": str(data.get("urgency", "high")).lower(),
        "note": str(data.get("note", "")).strip(),
    }


def print_request(req: dict[str, Any]) -> None:
    print("  +-------------------- Request details --------------------")
    print(f"  | Hospital    : {req['hospital']}")
    print(f"  | City        : {req['city']}")
    print(f"  | Blood group : {req['blood_group']}")
    print(f"  | Units       : {req['units']}")
    print(f"  | Urgency     : {req['urgency']}")
    print(f"  | Note        : {req['note']}")
    print("  +---------------------------------------------------------")


def edit_request(req: dict[str, Any]) -> dict[str, Any]:
    print("  Press Enter to keep the current value.")
    for field in ("hospital", "city", "blood_group", "units", "urgency", "note"):
        new = read_line(f"  {field} [{req[field]}]: ")
        if not new:
            continue
        if field == "blood_group":
            group = normalize_group(new)
            if group not in BLOOD_GROUPS:
                print(f"  '{new}' is not a valid blood group, keeping {req[field]}.")
                continue
            req[field] = group
        elif field == "units":
            if not new.isdigit() or int(new) < 1:
                print("  Units must be a whole number, keeping the old value.")
                continue
            req[field] = int(new)
        elif field == "urgency":
            if new.lower() not in {"critical", "high", "normal"}:
                print("  Urgency must be critical, high or normal, keeping the old value.")
                continue
            req[field] = new.lower()
        else:
            req[field] = new
    return req


def review_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """CHECKPOINT 1: staff confirms the details before any donor is searched."""
    print("\n[Checkpoint 1] Please check what the AI understood from the request.")
    while True:
        print_request(req)
        if req["blood_group"] not in BLOOD_GROUPS:
            print("  Blood group could not be read, please edit it.")
        choice = ask_choice("  [Y] Looks right   [E] Edit   [C] Cancel request: ", {"y", "e", "c"})
        if choice in (None, "c"):
            return None
        if choice == "e":
            req = edit_request(req)
            continue
        if req["blood_group"] not in BLOOD_GROUPS or not req["city"]:
            print("  Blood group and city are needed before searching.")
            continue
        return req


# --- STEP 2: AGENT FINDS DONORS ----------------------------------------------
MATCH_SYSTEM = """You are BloodBridge, a donor matching assistant working for a blood bank.
Follow these steps:
1. Call get_compatible_groups with the patient's blood group.
2. Call search_donors with the city and ALL the compatible groups.
3. Choose only donors where eligible is true. Prefer an exact blood group match first,
   then donors who donated the longest time ago.
4. Choose at most LIMIT donors.
Never make up donors or donor ids. Your final answer must be JSON only, like:
{"donors": [{"donor_id": "D001", "reason": "exact match, last donated 200 days ago"}],
 "summary": "one line about what you found"}"""


def fallback_match(req: dict[str, Any], limit: int) -> list[dict[str, str]]:
    """Plain Python matcher, used only if the agent's answer can't be read."""
    allowed = COMPATIBLE_DONORS[req["blood_group"]]
    pool = []
    for d in load_donors():
        if d["city"].lower() == req["city"].lower() and d["blood_group"] in allowed and eligibility(d)[0]:
            pool.append(d)
    pool.sort(key=lambda d: (d["blood_group"] != req["blood_group"], -days_since(d["last_donation"])))
    return [{"donor_id": d["donor_id"], "reason": "picked by built-in matcher"} for d in pool[:limit]]


def agent_find_donors(req: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    limit = req["units"] + 2  # a couple of backups in case someone says no
    prompt = (
        f"Patient needs {req['units']} unit(s) of {req['blood_group']} blood in {req['city']}. "
        f"Urgency: {req['urgency']}. Find up to {limit} donors."
    )
    answer = run_tool_loop(
        prompt,
        MATCH_TOOLS,
        model=MAIN_MODEL,
        system=MATCH_SYSTEM.replace("LIMIT", str(limit)),
        max_steps=6,
    )
    try:
        data = json.loads(_extract_json(answer))
        picks = data.get("donors", [])
        if isinstance(picks, list):
            return picks[:limit], str(data.get("summary", ""))
    except (json.JSONDecodeError, AttributeError):
        pass
    print("  [Agent] Could not read the agent's answer, using the built-in matcher instead.")
    return fallback_match(req, limit), "Built-in matcher used."


def safety_check(picks: list[dict[str, Any]], req: dict[str, Any]) -> list[dict[str, Any]]:
    """Re-check every donor the AI picked. The AI can be wrong, the rules can't."""
    donors = {d["donor_id"]: d for d in load_donors()}
    allowed = COMPATIBLE_DONORS[req["blood_group"]]
    final: list[dict[str, Any]] = []
    seen: set[str] = set()

    for pick in picks:
        donor_id = str(pick.get("donor_id", "")).strip().upper()
        donor = donors.get(donor_id)
        if donor is None:
            print(f"  [Safety Check] Removed {donor_id or '?'}: not in the donor list.")
            continue
        if donor_id in seen:
            continue
        if donor["blood_group"] not in allowed:
            print(f"  [Safety Check] Removed {donor['name']}: {donor['blood_group']} can't give to {req['blood_group']}.")
            continue
        if donor["city"].lower() != req["city"].lower():
            print(f"  [Safety Check] Removed {donor['name']}: lives in {donor['city']}.")
            continue
        ok, note = eligibility(donor)
        if not ok:
            print(f"  [Safety Check] Removed {donor['name']}: {note}.")
            continue
        seen.add(donor_id)
        final.append({**donor, "reason": str(pick.get("reason", "")), "eligibility": note})

    print(f"  [Safety Check] {len(final)} donor(s) passed.")
    return final


# --- STEP 3: DRAFT MESSAGES -----------------------------------------------------
DRAFT_SCHEMA = {
    "type": "object",
    "properties": {
        "messages": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "donor_id": {"type": "string"},
                    "message": {"type": "string"},
                },
                "required": ["donor_id", "message"],
            },
        }
    },
    "required": ["messages"],
}


def default_message(req: dict[str, Any], donor: dict[str, Any]) -> str:
    first = donor["name"].split()[0]
    return (
        f"Hi {first}, {req['hospital']} urgently needs {req['blood_group']} blood in "
        f"{req['city']}. You are a matching donor. Can you donate today? "
        "Please reply YES or NO. Thank you - BloodBridge"
    )


def draft_messages(req: dict[str, Any], donors: list[dict[str, Any]]) -> dict[str, str]:
    listing = "\n".join(f"- {d['donor_id']}: {d['name']} ({d['blood_group']})" for d in donors)
    prompt = (
        "Write a short SMS (under 60 words) to each donor below asking if they can donate blood.\n"
        f"Hospital: {req['hospital']}, City: {req['city']}, Blood group needed: {req['blood_group']}, "
        f"Urgency: {req['urgency']}.\n"
        "Use the donor's first name, be polite and calm, ask them to reply YES or NO, "
        "sign off as 'BloodBridge'. Don't mention the patient's details or make medical promises.\n\n"
        f"Donors:\n{listing}"
    )
    messages: dict[str, str] = {}
    try:
        data = chat_json(prompt, model=SMALL_MODEL, schema=DRAFT_SCHEMA, temperature=0.3)
        if isinstance(data, dict):
            for m in data.get("messages", []):
                if m.get("donor_id") and m.get("message"):
                    messages[str(m["donor_id"]).upper()] = str(m["message"]).strip()
    except Exception as exc:  # keep going with the template if drafting fails
        print(f"  [Draft] Could not draft with Gemini ({exc}), using the standard template.")

    for d in donors:
        messages.setdefault(d["donor_id"], default_message(req, d))
    return messages


# --- STEP 4: HUMAN REVIEW OF DONORS ---------------------------------------------
def review_donors(
    req: dict[str, Any],
    donors: list[dict[str, Any]],
    messages: dict[str, str],
) -> list[dict[str, Any]]:
    """CHECKPOINT 2: nothing is sent unless a person approves it."""
    print(f"\n[Checkpoint 2] Review each donor. {req['units']} unit(s) needed, "
          f"{len(donors)} donor(s) suggested.")
    decisions: list[dict[str, Any]] = []
    approved = 0

    for i, d in enumerate(donors, start=1):
        msg = messages[d["donor_id"]]
        print(f"\n  Donor {i} of {len(donors)}")
        print(f"  Name        : {d['name']} ({d['donor_id']})")
        print(f"  Blood group : {d['blood_group']}")
        print(f"  Phone       : {d['phone']}")
        print(f"  Status      : {d['eligibility']}")
        print(f"  Why picked  : {d['reason'] or '-'}")
        print(f"  Message     : {msg}")

        choice = ask_choice("  [A] Approve   [E] Edit message   [R] Reject: ", {"a", "e", "r"})
        entry = {"donor_id": d["donor_id"], "name": d["name"], "phone": d["phone"],
                 "ai_message": msg, "final_message": msg, "reject_reason": ""}

        if choice == "a":
            entry["action"] = "approved"
        elif choice == "e":
            new_msg = read_line("  Type the new message: ")
            if new_msg:
                entry["final_message"] = new_msg
                entry["action"] = "edited_and_approved"
            else:
                print("  Empty message, keeping the original.")
                entry["action"] = "approved"
        elif choice == "r":
            entry["action"] = "rejected"
            entry["reject_reason"] = read_line("  Reason (optional): ") or ""
        else:  # input closed: never send without a decision
            entry["action"] = "no_decision"

        if entry["action"] in ("approved", "edited_and_approved"):
            approved += 1
            label = "Edited and approved" if entry["action"] == "edited_and_approved" else "Approved"
            print(f"  -> {label} ({approved}/{req['units']} needed)")
        elif entry["action"] == "rejected":
            print("  -> Rejected, this donor will not be contacted.")
        else:
            print("  -> No decision made, this donor will not be contacted.")
        decisions.append(entry)

    return decisions


# --- STEP 5: SEND + LOG -------------------------------------------------------
def send_messages(request_id: str, reviewer: str, decisions: list[dict[str, Any]]) -> int:
    """Simulated send: prints and saves to outbox.json. No real SMS goes out."""
    sent = 0
    for d in decisions:
        if d["action"] not in ("approved", "edited_and_approved"):
            continue
        append_json(OUTBOX_FILE, {
            "request_id": request_id,
            "time": datetime.now().isoformat(timespec="seconds"),
            "to": d["name"],
            "phone": d["phone"],
            "message": d["final_message"],
            "approved_by": reviewer,
        })
        print(f"  [Sent] {d['name']} ({d['phone']})")
        sent += 1
    return sent


def run_request(raw: str, reviewer: str) -> None:
    request_id = "BB-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    audit: dict[str, Any] = {
        "request_id": request_id,
        "time": datetime.now().isoformat(timespec="seconds"),
        "reviewer": reviewer,
        "raw_request": raw,
    }

    print("\n[Step 1] Reading the request with Gemini...")
    parsed = parse_request(raw)
    audit["ai_parsed_request"] = dict(parsed)

    req = review_request(dict(parsed))
    if req is None:
        audit["status"] = "cancelled at checkpoint 1"
        append_json(AUDIT_FILE, audit)
        print("\nRequest cancelled. Nothing was sent. Logged to audit_log.json.")
        return
    audit["final_request"] = req
    audit["request_edited_by_staff"] = req != parsed

    print("\n[Step 2] Agent is searching for donors...")
    picks, summary = agent_find_donors(req)
    if summary:
        print(f"  [Agent] {summary}")
    donors = safety_check(picks, req)
    audit["agent_summary"] = summary
    audit["agent_picks"] = [str(p.get("donor_id", "")) for p in picks]

    if not donors:
        audit["status"] = "no eligible donors found"
        append_json(AUDIT_FILE, audit)
        print(f"\nNo eligible donors found in {req['city']}. "
              "Please contact nearby blood banks. Logged to audit_log.json.")
        return

    print("\n[Step 3] Drafting messages...")
    messages = draft_messages(req, donors)

    decisions = review_donors(req, donors, messages)
    audit["decisions"] = decisions

    print("\n[Step 5] Sending approved messages (simulated)...")
    sent = send_messages(request_id, reviewer, decisions)
    audit["messages_sent"] = sent
    audit["status"] = "completed"
    append_json(AUDIT_FILE, audit)

    print("\n=== Summary ===")
    print(f"  Request ID : {request_id}")
    print(f"  Approved   : {sent} of {len(donors)} suggested donor(s)")
    print(f"  Needed     : {req['units']} unit(s)")
    if sent < req["units"]:
        print("  Warning    : fewer donors approved than units needed. "
              "Consider nearby cities or other blood banks.")
    print("  Saved to outbox.json and audit_log.json")


def main() -> None:
    print("=== BloodBridge AI: Blood Donor Matching with Hospital Approval ===")
    print(f"Models: reader/drafter={SMALL_MODEL}, matching agent={MAIN_MODEL}\n")

    reviewer = prompt_user("Staff name (for the audit log): ")
    if reviewer is None:
        return

    picked = prompt_choice_or_custom(
        EXAMPLES,
        "Enter an example number or paste a blood request: ",
    )
    if picked is None:
        return
    _, raw = picked
    print(f"\nIncoming request: {raw}")
    run_request(str(raw), reviewer)


if __name__ == "__main__":
    main()

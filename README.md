# BloodBridge AI

**Blood donor matching agent with hospital approval (human in the loop)**

When a hospital needs blood urgently, someone at the blood bank has to go through the donor list, check who has a matching blood group, check who is actually allowed to donate right now, and then contact them. BloodBridge does the searching and the message writing. A staff member still has to approve every donor before anyone gets contacted.

The point is that the AI does the slow part, but it never contacts anyone on its own.

## Why a human is needed here

- Getting the blood group or eligibility wrong is a medical safety issue.
- Contacting donors without a reason, or contacting too many, annoys people and makes the blood bank look careless.
- Staff often know things the data doesn't (someone already called, a donor is travelling, etc.).
- The hospital needs to know who approved what. That's why every decision is logged.

## How it works

```
Hospital request (plain text)
      |
      v
1. Gemini reads the request -> hospital, city, blood group, units, urgency
      |
      v
  CHECKPOINT 1: staff confirms or edits the details (or cancels)
      |
      v
2. Agent uses tools to find donors
     - get_compatible_groups  (who can give to this blood group)
     - search_donors          (donors in that city with those groups)
     - check_eligibility      (90 day gap + available)
      |
      v
3. Safety check in plain Python: re-checks group, city and eligibility
   for every donor the agent picked, and removes anyone who doesn't pass
      |
      v
4. Gemini drafts a short SMS for each donor
      |
      v
  CHECKPOINT 2: for each donor -> Approve / Edit message / Reject (with reason)
      |
      v
5. Only approved messages go to outbox.json (simulated, no real SMS)
   Everything is written to audit_log.json
```

There are two checkpoints on purpose. The first one catches the AI misreading the request (for example O+ instead of O-) before any searching happens. The second one is the actual approval before contact.

The safety check is there because the agent is an LLM and could pick a wrong donor. The rules for blood compatibility and the 90 day gap are fixed, so they're also enforced in normal code and don't depend only on the model.

## Setup

Python 3.10+.

```
pip install google-genai python-dotenv httpx
```

Create a `.env` file in this folder:

```
GEMINI_API_KEY=your_key_here
```

## Running

```
py bloodbridge.py
```

1. Enter your name (it goes in the audit log).
2. Pick an example request (1, 2 or 3) or paste your own, like:
   `Need 2 units of A positive at Sunrise Hospital Coimbatore, high priority`
3. Check the details and type `Y`, `E` to edit, or `C` to cancel.
4. For each suggested donor type `A` to approve, `E` to change the message, or `R` to reject.

## Files

```
bloodbridge.py     the agent and both checkpoints
gemini_client.py   Gemini helper (API calls, tool loop, retries)
donors.csv         20 sample donors (made-up names and numbers)
outbox.json        created when messages are approved
audit_log.json     created on every run, keeps all decisions
```

## Blood compatibility used

| Patient | Can receive from |
|---|---|
| O- | O- |
| O+ | O+, O- |
| A- | A-, O- |
| A+ | A+, A-, O+, O- |
| B- | B-, O- |
| B+ | B+, B-, O+, O- |
| AB- | AB-, A-, B-, O- |
| AB+ | everyone |

Donors need at least 90 days since their last donation and must be marked `available = yes`.

## Sample data notes

The donor list is set up so the examples show the checks working:

- Coimbatore O-: 6 donors, but Priya donated recently and Divya is marked unavailable, so only 4 are suggested.
- Chennai AB-: Ashwin and Gokul donated recently, so they get skipped.

Eligibility is worked out from today's date, so the results change a bit depending on when you run it.

## Limitations

- Messages aren't really sent. They're just saved to `outbox.json`.
- Only searches the exact city given, not nearby areas.
- Donor data is a CSV, not a real database.

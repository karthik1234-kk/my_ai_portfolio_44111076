"""Generate a realistic 100-record synthetic call_transcripts.csv dataset.

All customer details are purely fictional; no real phone numbers, card
numbers, or personal addresses are included.
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "call_transcripts.csv"

AGENTS: List[str] = [f"AG{i:03d}" for i in range(1, 13)]  # 12 masked agents

FIRST_NAMES = [
    "Avery", "Jordan", "Morgan", "Cameron", "Riley", "Taylor",
    "Casey", "Quinn", "Skyler", "Devon", "Rowan", "Parker",
]

CUSTOMER_NAMES = [
    "Alex", "Priya", "Daniel", "Sofia", "Marcus", "Hannah",
    "Liam", "Nadia", "Ethan", "Chloe", "Rohan", "Maya",
]

GREETINGS = {
    "formal": lambda ag: f"Agent: Thank you for calling Northstar Customer Support. My name is {ag}. How may I assist you today?",
    "warm": lambda ag: f"Agent: Good afternoon, you are speaking with {ag} at Northstar Care. What can I help you sort out today?",
    "casual": lambda ag: f"Agent: Hi there, {ag} here from Northstar Support. How can I help?",
    "none": lambda _ag: "Agent: Please share what you are calling about so I can pull up the queue.",
}

CLOSINGS = {
    "polite": "Agent: Thank you for contacting Northstar Support today. Have a wonderful rest of your day.",
    "check_in": "Agent: Is there anything else I can assist you with today? If not, thanks for calling and take care.",
    "none": None,
}

SCENARIOS: List[Dict[str, str]] = [
    {
        "topic": "duplicate_charge",
        "customer_open": "I noticed two identical charges on my monthly statement from Tuesday and I need one reversed.",
        "action_resolved": "I reviewed your billing ledger, confirmed the duplicate authorization, and processed a full reversal for the extra charge.",
        "outcome_resolved": "The refund confirmation has been emailed to your registered address and will settle within 3 to 5 business days.",
        "action_unresolved": "I located the pending duplicate entry, which is still awaiting settlement from the payment processor before we can reverse it.",
        "outcome_unresolved": "I have flagged the transaction under case {case_id} and scheduled a billing callback once settlement clears tomorrow.",
    },
    {
        "topic": "internet_outage",
        "customer_open": "My home fiber connection keeps dropping every twenty minutes since yesterday evening.",
        "action_resolved": "I ran remote diagnostics on your router line, detected signal packet loss, and pushed a firmware reset plus booked a line technician.",
        "outcome_resolved": "Your technician visit is confirmed for tomorrow morning under reference {case_id}.",
        "action_unresolved": "I ran remote line diagnostics and found an active neighborhood node outage affecting your area.",
        "outcome_unresolved": "Network engineering is working on the node repair under {case_id}, and an SMS outage alert has been enabled for your account.",
    },
    {
        "topic": "missing_package",
        "customer_open": "My order shows delivered on the portal, but nothing arrived at my doorstep.",
        "action_resolved": "I checked the courier scan GPS log, saw it was dropped at the wrong building, and dispatched a priority replacement shipment.",
        "outcome_resolved": "Your replacement order is booked with express delivery under tracking reference {case_id}.",
        "action_unresolved": "I reviewed the courier proof-of-delivery photo and opened a carrier trace investigation.",
        "outcome_unresolved": "The carrier investigation {case_id} takes up to 48 hours before we can authorize a replacement or refund.",
    },
    {
        "topic": "account_lockout",
        "customer_open": "I am locked out of my online portal after resetting my password twice.",
        "action_resolved": "I cleared the temporary security lock, verified your recovery channel, and sent a fresh one-time reset link.",
        "outcome_resolved": "You confirmed you can now sign in to the portal; case {case_id} is closed.",
        "action_unresolved": "Your account lock was triggered by a multi-factor token sync error that requires identity desk approval.",
        "outcome_unresolved": "I escalated your unlock request to our security operations team under ticket {case_id} for review within 4 hours.",
    },
    {
        "topic": "subscription_renewal",
        "customer_open": "My annual plan auto-renewed this morning even though I meant to switch to monthly billing.",
        "action_resolved": "I cancelled the annual renewal cycle, switched your plan to monthly billing, and issued a prorated credit.",
        "outcome_resolved": "Your updated monthly schedule and credit receipt are recorded under {case_id}.",
        "action_unresolved": "The renewal invoice was billed through a third-party app store, so our billing console cannot modify it directly.",
        "outcome_unresolved": "I documented your cancellation request under {case_id} and provided the app-store refund claim steps.",
    },
    {
        "topic": "damaged_item",
        "customer_open": "The smart thermostat I ordered arrived with a cracked display screen.",
        "action_resolved": "I approved an instant warranty swap, emailed a prepaid return label, and queued a brand-new unit for dispatch.",
        "outcome_resolved": "Your replacement shipment and return label details are saved under {case_id}.",
        "action_unresolved": "Our warehouse team needs photos of the outer shipping box before releasing a damage replacement.",
        "outcome_unresolved": "I sent an upload link tied to {case_id} so we can ship your replacement as soon as the photos arrive.",
    },
    {
        "topic": "appointment_reschedule",
        "customer_open": "I need to move my Friday installation window because I have a conflict at work.",
        "action_resolved": "I checked the regional dispatch calendar and moved your installation to Monday afternoon between 1 PM and 3 PM.",
        "outcome_resolved": "Your updated appointment slot is locked in under booking reference {case_id}.",
        "action_unresolved": "All technician slots in your zone are fully booked for the next five days due to storm reschedules.",
        "outcome_unresolved": "I placed you on the priority cancellation waitlist under {case_id} and will notify you if an earlier slot opens.",
    },
    {
        "topic": "plan_upgrade",
        "customer_open": "I want to upgrade my data tier before traveling next week without losing my current discount.",
        "action_resolved": "I applied the upgrade to the Plus tier while preserving your loyalty discount on the account.",
        "outcome_resolved": "The new data allowance is active immediately under order {case_id}.",
        "action_unresolved": "The legacy promotional code on your account is incompatible with the new Plus tier under current rules.",
        "outcome_unresolved": "I saved a comparison quote under {case_id} and escalated an exception request to the retention desk.",
    },
    {
        "topic": "refund_delay",
        "customer_open": "I returned my router two weeks ago and still have not seen the deposit refund.",
        "action_resolved": "I matched the warehouse scan receipt to your account and released the held deposit refund manually.",
        "outcome_resolved": "The deposit refund is processed under {case_id} and will appear within 3 working days.",
        "action_unresolved": "The return parcel is still in transit at the regional sorting hub without a final warehouse scan.",
        "outcome_unresolved": "I linked the return tracking to {case_id} so the refund triggers automatically on warehouse check-in.",
    },
    {
        "topic": "promo_credit",
        "customer_open": "I signed up using a referral code last month, but the welcome credit never appeared on my bill.",
        "action_resolved": "I verified the referral eligibility on your signup date and applied the promotional credit directly to your next invoice.",
        "outcome_resolved": "Your adjusted invoice balance is confirmed under reference {case_id}.",
        "action_unresolved": "The referral link was entered after checkout, which requires manual marketing team validation.",
        "outcome_unresolved": "I submitted a promo adjustment ticket {case_id} with a 2-business-day turnaround.",
    },
]

EMPATHY_LINES = [
    "Agent: I completely understand how frustrating that delay must feel, and I appreciate you bringing it to us.",
    "Agent: That does sound stressful, especially when you expected this to be straightforward. Let me look into it right away.",
    "Agent: I am sorry for the inconvenience this has caused you today; I will take ownership of checking this for you.",
]


def _build_short_edge_transcript(idx: int, agent_name: str, cust_name: str, resolved: str) -> str:
    """Create realistic very short call transcripts (18-55s)."""
    variant = idx % 3
    if variant == 0:
        # Quick status confirmation (resolved)
        return "\n".join([
            f"Agent: Hi there, {agent_name} at Northstar Support. How can I help?",
            f"Customer: Hi, this is {cust_name}. Just checking if ticket REF-{5000 + idx} was closed.",
            "Agent: Let me verify your registered email prefix on the account.",
            "Customer: Confirmed, it matches.",
            f"Agent: Yes, REF-{5000 + idx} was completed this morning and confirmation was sent.",
            "Customer: Great, thanks!",
            "Agent: Thanks for calling Northstar Support. Have a great day.",
        ])
    if variant == 1:
        # Wrong department / accidental dial (unresolved)
        return "\n".join([
            f"Agent: Good afternoon, {agent_name} speaking.",
            "Customer: Oh sorry, I dialed the wrong extension—I needed hardware sales.",
            "Agent: No problem at all. I can transfer you over or you can call our sales desk directly.",
            "Customer: I will redial sales, thanks.",
        ])
    # Sudden audio drop edge case (unresolved)
    return "\n".join([
        f"Agent: Welcome to Northstar Support, my name is {agent_name}.",
        "Hello? Can you hear me? My signal is breaking up.",
        "[Crosstalk] Agent: I can barely hear you—could you repeat your reference number?",
        "Customer: It is REF— [audio disconnected]",
    ])


def generate_dataset(total_rows: int = 100, seed: int = 51) -> List[Dict[str, object]]:
    """Generate exactly total_rows synthetic call records with realistic variety."""
    rng = random.Random(seed)
    start_date = date(2026, 1, 2)
    records: List[Dict[str, object]] = []

    for i in range(1, total_rows + 1):
        call_id = f"CALL{i:03d}"
        agent_id = AGENTS[(i - 1) % len(AGENTS)]
        agent_name = FIRST_NAMES[(i - 1) % len(FIRST_NAMES)]
        cust_name = CUSTOMER_NAMES[(i * 3) % len(CUSTOMER_NAMES)]
        call_dt = (start_date + timedelta(days=(i * 2) % 75)).isoformat()
        ref_id = f"REF-{5000 + i}"
        case_id = f"NS-{1000 + i}"

        # Duration buckets: ~15 short, ~55 medium, ~30 long
        if i % 7 == 0:
            duration_sec = rng.randint(18, 54)
            is_short_edge = True
        elif i % 3 == 0:
            duration_sec = rng.randint(420, 840)
            is_short_edge = False
        else:
            duration_sec = rng.randint(115, 345)
            is_short_edge = False

        # ~72% resolved, ~28% unresolved
        if is_short_edge:
            resolved = "Yes" if (i % 3 == 0) else "No"
            transcript = _build_short_edge_transcript(i, agent_name, cust_name, resolved)
            records.append(
                {
                    "call_id": call_id,
                    "agent_id": agent_id,
                    "call_date": call_dt,
                    "duration_sec": duration_sec,
                    "transcript": transcript,
                    "resolved": resolved,
                }
            )
            continue

        resolved = "No" if (i % 4 == 0 or i % 11 == 0) else "Yes"
        scenario = SCENARIOS[(i - 1) % len(SCENARIOS)]

        # Vary greeting, verification, empathy, closing realistically
        greeting_key = ["formal", "warm", "casual", "formal", "none"][i % 5]
        has_verification = (i % 5 != 2)  # ~80% verify, ~20% skip
        has_empathy = (i % 3 != 1)       # ~67% explicit empathy
        closing_key = ["polite", "check_in", "polite", "none"][i % 4]

        has_crosstalk = (i % 9 == 0)
        has_missing_label = (i % 8 == 0)

        lines: List[str] = [GREETINGS[greeting_key](agent_name)]

        cust_line = f"Customer: Hi, my name is {cust_name}. {scenario['customer_open']}"
        if has_missing_label:
            # Omit Customer: prefix on opening problem line for edge-case testing
            lines.append(f"Hi, my name is {cust_name}. {scenario['customer_open']}")
        else:
            lines.append(cust_line)

        lines.append(f"Customer: My reference number is {ref_id} if that helps.")

        if has_crosstalk:
            lines.append(
                "[Crosstalk] Customer: Sorry, go ahead—I didn't mean to talk over you. Agent: No worries at all, please continue."
            )

        if has_verification:
            if i % 2 == 0:
                lines.append("Agent: Before I access your account details, could you confirm your registered email address and postcode?")
            else:
                lines.append("Agent: For security verification, could you confirm the security PIN on your profile?")
            lines.append(f"Customer: Yes, I confirmed both and the reference is {ref_id}.")
            lines.append("Agent: Thank you, the security verification check is complete.")
        else:
            lines.append("Agent: I will check the general case queue first without opening private account verification.")

        if has_empathy:
            lines.append(EMPATHY_LINES[i % len(EMPATHY_LINES)])

        if duration_sec >= 420:
            lines.append("Customer: I also checked the website FAQ earlier, and it gave conflicting steps.")
            lines.append("Agent: Thank you for letting me know; I am reviewing the full activity log so you do not have to repeat anything.")

        if resolved == "Yes":
            lines.append(f"Agent: {scenario['action_resolved']}")
            lines.append(f"Agent: {scenario['outcome_resolved'].format(case_id=case_id)}")
            lines.append("Customer: That makes total sense. Thank you for sorting that out.")
        else:
            lines.append(f"Agent: {scenario['action_unresolved']}")
            lines.append(f"Agent: {scenario['outcome_unresolved'].format(case_id=case_id)}")
            lines.append("Customer: Okay, I understand the next step. Please keep me updated.")

        closing_line = CLOSINGS[closing_key]
        if closing_line:
            lines.append(closing_line)

        records.append(
            {
                "call_id": call_id,
                "agent_id": agent_id,
                "call_date": call_dt,
                "duration_sec": duration_sec,
                "transcript": "\n".join(lines),
                "resolved": resolved,
            }
        )

    return records


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    records = generate_dataset(total_rows=100, seed=51)
    fieldnames = [
        "call_id",
        "agent_id",
        "call_date",
        "duration_sec",
        "transcript",
        "resolved",
    ]
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"SUCCESS: Generated {len(records)} valid records in {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

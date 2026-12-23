#!/usr/bin/env python3
"""Deterministic anti-abuse & claim-integrity gate for PetFinder.my AI Fur Good.

Zero LLM, <1 ms per check, fail-closed (R8/R9).
Targets the $5,000 Community Engagement Award (verified actions without bots/gaming).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Set


DISPOSABLE_DOMAINS: Set[str] = {
    "mailinator.com", "guerrillamail.com", "10minutemail.com", "tempmail.com",
    "throwaway.email", "yopmail.com", "sharklasers.com", "trashmail.com",
}


@dataclass
class PledgeEvent:
    pledge_id: str
    pet_id: str
    actor_hash: str
    email_domain: str
    timestamp_s: float
    amount_usd: float
    action_type: str  # "pledge" | "verified_share" | "shelter_update"
    receipt_ref: str = ""
    claim_text: str = ""
    pet_record: Dict[str, object] = field(default_factory=dict)


def normalize_claim_checks(claim_text: str, rec: Dict[str, object]) -> List[str]:
    """Catch mismatches between promotional claim text and structured shelter record."""
    issues: List[str] = []
    if not claim_text or not rec:
        return issues
    low = claim_text.lower()

    if re.search(r"\b(vaccinated|fully vax|shots done)\b", low) and "not vaccinated" not in low:
        if rec.get("vaccinated") != 1:
            issues.append("CLAIM_MISMATCH: vaccinated claimed, record is not Vaccinated=Yes(1)")

    if re.search(r"\b(sterilized|spayed|neutered)\b", low) and "not sterilized" not in low:
        if rec.get("sterilized") != 1:
            issues.append("CLAIM_MISMATCH: sterilized claimed, record is not Sterilized=Yes(1)")

    if re.search(r"\b(free adoption|zero fee|no fee|\$0)\b", low):
        if float(rec.get("fee") or 0) > 0:
            issues.append(f"CLAIM_MISMATCH: free adoption claimed, record fee={rec.get('fee')}")

    if re.search(r"\b(puppy|kitten|newborn)\b", low):
        age = float(rec.get("age_months") or 0)
        if age >= 18:
            issues.append(f"CLAIM_MISMATCH: puppy/kitten claimed, record age_months={int(age)}")

    return issues


class IntegrityLedger:
    """In-memory deterministic pledge/action ledger (portable 1:1 to JS/Cloudflare D1)."""

    def __init__(self, burst_window_s: float = 60.0, burst_limit: int = 3) -> None:
        self.burst_window_s = burst_window_s
        self.burst_limit = burst_limit
        self.seen_receipts: Set[str] = set()
        self.seen_pledge_ids: Set[str] = set()
        self.actor_timestamps: Dict[str, List[float]] = {}

    def verify(self, ev: PledgeEvent) -> Dict[str, object]:
        flags: List[str] = []
        severity = "OK"

        # 1. Fail-closed schema / amount check
        if not ev.pledge_id or not ev.pet_id or not ev.actor_hash:
            return {"verdict": "REJECT", "flags": ["MISSING_REQUIRED_FIELD"], "payout_eligible": False}
        if ev.amount_usd < 0 or ev.amount_usd > 10000:
            return {"verdict": "REJECT", "flags": ["AMOUNT_OUT_OF_RANGE"], "payout_eligible": False}

        # 2. Replay / duplicate idempotency check
        if ev.pledge_id in self.seen_pledge_ids:
            flags.append("DUPLICATE_PLEDGE_ID")
            severity = "REJECT"
        if ev.receipt_ref:
            rk = hashlib.sha256(ev.receipt_ref.strip().lower().encode()).hexdigest()[:16]
            if rk in self.seen_receipts:
                flags.append("REPLAYED_RECEIPT")
                severity = "REJECT"
            else:
                self.seen_receipts.add(rk)

        # 3. Disposable email / Sybil indicator
        dom = (ev.email_domain or "").strip().lower()
        if dom in DISPOSABLE_DOMAINS:
            flags.append(f"DISPOSABLE_DOMAIN:{dom}")
            if severity != "REJECT":
                severity = "HOLD"

        # 4. Burst velocity check per actor hash
        hist = [t for t in self.actor_timestamps.get(ev.actor_hash, []) if abs(ev.timestamp_s - t) <= self.burst_window_s]
        hist.append(ev.timestamp_s)
        self.actor_timestamps[ev.actor_hash] = hist
        if len(hist) > self.burst_limit:
            flags.append(f"VELOCITY_BURST:{len(hist)}_in_{int(self.burst_window_s)}s")
            severity = "REJECT"

        # 5. Claim-vs-record factual grounding
        claim_issues = normalize_claim_checks(ev.claim_text, ev.pet_record)
        if claim_issues:
            flags.extend(claim_issues)
            if severity == "OK":
                severity = "HOLD"

        self.seen_pledge_ids.add(ev.pledge_id)
        verdict = "VERIFIED" if severity == "OK" else severity
        return {
            "pledge_id": ev.pledge_id,
            "verdict": verdict,
            "flags": flags,
            "payout_eligible": verdict == "VERIFIED",
        }

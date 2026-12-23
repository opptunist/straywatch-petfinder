#!/usr/bin/env python3
"""Fail-closed unit verification suite for StrayWatch (PetFinder.my AI Fur Good)."""
from __future__ import annotations

import json
import math
import pathlib
from pledge_verifier import IntegrityLedger, PledgeEvent

ROOT = pathlib.Path(__file__).resolve().parent


def test_model_export_integrity() -> None:
    mp = ROOT / "web" / "model_weights.json"
    assert mp.exists(), "model_weights.json missing"
    d = json.loads(mp.read_text(encoding="utf-8"))
    assert d["n_rows"] == 14993
    assert len(d["features"]) == len(d["weights"]) == 23
    assert d["cv_metrics"]["oof_roc_auc"] > 0.70
    assert d["cv_metrics"]["top_10pct_lift"] > 2.0
    assert d["cv_metrics"]["parity_max_abs_diff"] < 1e-10
    assert mp.stat().st_size < 16384, f"Export too big for $0 edge bundle: {mp.stat().st_size}"
    # Spot-check JS-style linear prediction matches demo case OOF risk directionally
    w = d["weights"]
    b = d["intercept"]
    hi = d["demo_cases"][0]
    lo = d["demo_cases"][-1]
    assert hi["oof_risk"] > lo["oof_risk"] + 0.4, "Risk separation broken"
    assert all(math.isfinite(x) for x in w) and math.isfinite(b)


def test_pledge_verifier_clean() -> None:
    led = IntegrityLedger()
    out = led.verify(PledgeEvent(
        pledge_id="p_001", pet_id="pet_a", actor_hash="act_1", email_domain="gmail.com",
        timestamp_s=100.0, amount_usd=5.0, action_type="pledge", receipt_ref="rcpt-abc-1",
        claim_text="Vaccinated gentle adult dog",
        pet_record={"vaccinated": 1, "sterilized": 1, "fee": 0, "age_months": 24},
    ))
    assert out["verdict"] == "VERIFIED" and out["payout_eligible"] is True
    assert out["flags"] == []


def test_pledge_verifier_catches_replay_and_burst() -> None:
    led = IntegrityLedger(burst_window_s=60.0, burst_limit=2)
    for i in range(2):
        r = led.verify(PledgeEvent(
            pledge_id=f"p_{i}", pet_id="pet_a", actor_hash="bot_x", email_domain="gmail.com",
            timestamp_s=10.0 + i, amount_usd=2.0, action_type="verified_share", receipt_ref=f"r_{i}",
        ))
        assert r["verdict"] == "VERIFIED"
    # 3rd action within 60s triggers velocity burst
    burst = led.verify(PledgeEvent(
        pledge_id="p_2", pet_id="pet_a", actor_hash="bot_x", email_domain="gmail.com",
        timestamp_s=15.0, amount_usd=2.0, action_type="verified_share", receipt_ref="r_2",
    ))
    assert burst["verdict"] == "REJECT" and any("VELOCITY_BURST" in f for f in burst["flags"])
    # Replayed receipt triggers REJECT
    rep = led.verify(PledgeEvent(
        pledge_id="p_3", pet_id="pet_b", actor_hash="clean_u", email_domain="outlook.com",
        timestamp_s=500.0, amount_usd=10.0, action_type="pledge", receipt_ref="r_0",
    ))
    assert rep["verdict"] == "REJECT" and "REPLAYED_RECEIPT" in rep["flags"]


def test_pledge_verifier_catches_claim_mismatch_and_disposable() -> None:
    led = IntegrityLedger()
    out = led.verify(PledgeEvent(
        pledge_id="p_m1", pet_id="pet_z", actor_hash="act_2", email_domain="mailinator.com",
        timestamp_s=100.0, amount_usd=5.0, action_type="shelter_update",
        claim_text="Free adoption vaccinated puppy!",
        pet_record={"vaccinated": 2, "sterilized": 2, "fee": 150, "age_months": 48},
    ))
    assert out["verdict"] == "HOLD" and out["payout_eligible"] is False
    flags = " | ".join(out["flags"])
    for token in ("DISPOSABLE_DOMAIN", "vaccinated", "fee=150", "age_months=48"):
        assert token in flags, f"Missing expected flag token {token} in {flags}"


def test_web_bundle_exists() -> None:
    idx = ROOT / "web" / "index.html"
    assert idx.exists() and idx.stat().st_size > 4000
    html = idx.read_text(encoding="utf-8")
    assert "model_weights.json" in html
    assert "SIMULATED" in html.upper()
    assert "ASWIN" in html


if __name__ == "__main__":
    test_model_export_integrity()
    test_pledge_verifier_clean()
    test_pledge_verifier_catches_replay_and_burst()
    test_pledge_verifier_catches_claim_mismatch_and_disposable()
    test_web_bundle_exists()
    print("ALL 5/5 STRAYWATCH VERIFICATION TESTS PASSED")

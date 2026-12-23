# StrayWatch — Zero-Cost Shelter Triage & Verified Micro-Sponsorship

Live zero-cost interactive app: **https://opptunist.github.io/straywatch-petfinder/**

Built for **PetFinder.my – AI Fur Good** ($50,000 Kaggle Hackathon).
Targets Main Track, Budget Deployment ($0/mo hosting & inference), Community Engagement (deterministic anti-bot & claim-integrity gate), and Premium Feature (listing optimizer + sandboxed micro-sponsorship simulator).

## Measured 5-Fold Stratified CV Results (`N = 14,993`)
- **OOF ROC-AUC:** `0.7271` (`[0.731, 0.7368, 0.711, 0.726, 0.7309]`)
- **OOF PR-AUC:** `0.4958` · **Brier:** `0.1754` (`BSS = 0.1300`)
- **Top-decile long-stay rate:** `59.13%` (`2.11x` lift over `27.99%` base rate)
- **Zero photos vs 4+ photos:** `62.46%` vs `22.92%` long-stay (`-39.5 pp`)
- **Unstandardized parity error:** `2.78e-16` (`model_weights.json`, `7,345 B`)
- **Verification suite (`python test_all.py`):** `5/5` passed

*Uses only permitted starter CSV tables (`train.csv`) and simulated sandbox pledges. Zero scraping of production PetFinder.my.*

# StrayWatch — Zero-Cost Long-Stay Triage & Verified Micro-Sponsorship

**Kaggle Writeup Draft · PetFinder.my – AI Fur Good ($50,000 · 195 teams · Closes 2027-02-28)**
**Awards targeted:** Main Track ($20k/$10k/$5k) · Budget Deployment ($5k) · Community Engagement ($5k) · Premium Feature ($5k)

## 1. The Real Problem
Across **14,993 historical PetFinder.my listings**, **27.99% (4,197 pets)** sit past 100 days (`AdoptionSpeed == 4`). Shelters have near-zero budgets for cloud GPUs or SaaS tools, and community micro-fundraising fails when Sybil accounts or exaggerated promo claims erode donor trust.

## 2. What We Built (Zero-Cost Working Prototype)
1. **7.3 KB Client-Side Long-Stay Risk Model (`train_and_audit.py` → `web/model_weights.json`):**
   - Pure NumPy Newton-IRLS L2 Logistic Regression across **23 non-leaking features**.
   - **5-fold stratified CV**: **`OOF ROC-AUC = 0.7271`** (`[0.731, 0.7368, 0.711, 0.726, 0.7309]`), **`PR-AUC = 0.4958`**, **`Brier = 0.1754` (`BSS = 0.1300`)**.
   - **Top-decile capture**: **`59.13%`** actual long-stay rate (**`2.11×` lift** over baseline); top 20% highest-risk pets capture **`38.81%`** of all &gt;100-day stays.
   - **Unstandardized parity check**: max absolute diff `2.78e-16` between Python standardized fit and raw dot-product JS export.
   - **Hosting & inference cost**: **`$0.00/month`** (static HTML + 7.3 KB JSON, `&lt;1 ms` inference in-browser).
2. **Deterministic Anti-Bot & Claim-Integrity Gate (`pledge_verifier.py`):**
   - Zero-LLM, fail-closed gate verifying every simulated pledge, share, and shelter claim in `&lt;1 ms`.
   - Blocks velocity bursts (`>3` events / 60 s per actor hash), replayed receipt hashes, disposable domains, and factual mismatches (e.g., claiming *"Free adoption vaccinated puppy"* when the record shows `fee=150`, `vaccinated=2`, `age=48 months`).
3. **Interactive Listing Optimizer & Simulated Care Sponsorship (`web/index.html`):**
   - Live counterfactual uplifts computed from exact trained weights (`+photos`, `240-char story`, `pet name`, `10s clip`, `vaccine verification`).
   - Sandboxed `$2 / $5 / $10` care sponsorship simulator wired directly into the Anti-Bot Gate (zero real payments).

## 3. Data-Backed Findings (Zero Invented Numbers)
- **Zero photos (`PhotoAmt = 0`)**: **`62.46%`** long-stay vs **`22.92%`** with `4+` photos (**`-39.5 pp`**).
- **Unnamed listings**: **`34.69%`** long-stay vs **`27.33%`** named (**`-7.4 pp`**).
- **Confounding trap we explicitly surfaced**: raw sterilized rate is **`41.63%`** vs **`24.44%`** non-sterilized because adult shelter pets are far more likely to be sterilized than young puppies/kittens — dashboards must never treat raw correlation as causal.
- **Anti-scraping compliance**: built exclusively on the permitted PetFinder.my starter `train.csv` and lookup tables; zero automated traffic to production PetFinder.my.

## 4. Verification Status
`test_all.py`: **`5/5` passed** (model parity, clean pledge, bot burst + receipt replay rejection, claim mismatch + disposable domain hold, web bundle integrity).

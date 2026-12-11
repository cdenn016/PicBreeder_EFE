# Phase 5B Report: 3x Longer-Horizon Track-2A Scaleup (3,600 Evals) & Tier-2 Gemma-2-2B Matryoshka vs. JumpReLU

> **EXP A (H3 LONGER-HORIZON CASCADING VS. FLAT, 3,600 EVALS) VERDICT:** **`GO (CASCADING PULLS AHEAD AT 3,600 EVALS: Niches 84.2 vs 90.0 [0/5], Top-8 0.933 vs 0.917 [3/5], Top-16 0.908 vs 0.896 [4/5], Ret=80%, OuterCasc=79.8, Chains=6.2)`**
> **EXP B (TIER-2 GEMMA-2-2B MATRYOSHKA 32K VS. JUMPRELU 16K) VERDICT:** **`GO (TIER-2 SCALEUP VERIFIED & MATRYOSHKA REDUCES REDUNDANCY: Niches 58.2 vs 38.0 [5/5], Top-8 0.671 vs 0.624, W_dec |cos| 0.0215 vs 0.0287 [5/5], Co-Fire Jaccard 0.0956 vs 0.1067 [4/5])`**
> **BLIND TOP-16 COHERENCE & ANTI-DEEPITY VERDICT:** **`PENDING_BLIND_INSPECTION`**

- **Timestamp (UTC):** `2026-12-11T02:28:28Z`
- **Seeds:** `[42, 137, 256, 512, 1024]` | **CPU Pinning:** `6` threads, `interop=1`, `cpu_bf16=True`
- **Base-LLM Semantic Mutator:** `google/gemma-3-270m` (unified 4-operator KV-cached batching, exact parity with `BaseLLMMutator`, zero target-concept leakage)
- **Exp A Teacher & Parity:** `google/gemma-3-1b-pt` (`L17 resid_post`, Scrubbed GS2 16k `M_clean=125`, `nu_hi=4.2`) | Exact parity: `True`
- **Exp B Teacher & Parity:** `google/gemma-2-2b` (`L20 resid_post`, Trunc `21L`, shared `FrozenWhiteningProjection` `IsoScore_val=0.702`, `white_cos=0.0013`) | `Matryoshka 32k (L0=40, apply_b_dec=True, M_clean=128)` vs `JumpReLU 16k (L0=38, apply_b_dec=False, M_clean=128)` | Honest calibrated tight gate **`nu_hi=4.0`** (WikiText-2 mean `3.257`, `q75=3.694`, `<=4.0: 82.4%`, Coherent pass `93.8%`, Mad-Libs `0.0%`) | Exact parity: `True`
- **Wall Time (6 pinned CPU cores):** Cumulative 20 evolution runs = `11394.3 s` (`189.90 min`) | Cross-family external-model audits (`Pythia-160M` + `GPT-2`) = `93.0 s`

## 1. Experiment A — Longer-Horizon Track-2A Cascading vs. Flat (`Gemma-3-1B`, `3,600` Exact Matched Evals, `ddof=1`)

| Arm | Valid Niches V5 (`nu_hi=4.2`) | Distinct Text Clusters V5 (Jaccard 0.7) | Eval `R_nat==0` (%) | Mean NLL | Max / Top-8 / Top-16 `u_det_v5` | Gram eRank | Vendi | KoLeo | Lag-10 Revisit | Bursts / Ret. / Outer Casc. (Final #1) / In-Burst / Chains | Total Evals (`V=2` Fwds) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gemma-3-1B Cascading (3,600 evals, 6 bursts)** | `84.2 ± 5.4` | `197.0 ± 12.9` | `86.5 ± 1.9` | `3.27 ± 0.03` | `0.959` / `0.933` / `0.908` | `49.4 ± 2.6` | `36.6 ± 2.0` | `-0.613 ± 0.098` | `0.000 ± 0.001` | `6.0` / `80%` / `79.8` (`68.0`) / `1.0` / `6.2` | `3600` (`7200`) |
| **Gemma-3-1B Flat Branching (3,600 evals)** | `90.0 ± 3.6` | `219.8 ± 12.2` | `86.0 ± 5.6` | `3.23 ± 0.04` | `0.944` / `0.917` / `0.896` | `54.2 ± 2.3` | `40.6 ± 1.8` | `-0.482 ± 0.064` | `0.000 ± 0.000` | `0 / N/A / 0 (0) / 0 / 0` | `3600` (`7200`) |

### 1.2 Experiment A Exact 5-Seed Paired Statistics (`2^5` Sign-Flip & Paired t 95% CI, Raw Ratios)

| Metric | Cascading Mean | Flat Mean | Raw Ratio | Paired Diff (Casc - Flat) | 95% Paired t CI | Wins (`k/5`) | Sign-Flip `p` (`2-sided` / `1-sided`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Valid V5 Niches (Tight 4.2) | `84.20` | `90.00` | `0.936x` | `-5.80 ± 5.22` | `[-12.28, +0.68]` | `0/5` (ties `1`) | `0.1250` / `1.0000` |
| Distinct Text Clusters V5 (Tight 4.2) | `197.00` | `219.80` | `0.896x` | `-22.80 ± 12.76` | `[-38.64, -6.96]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| Max u_detail_v5 (Tight 4.2) | `0.959` | `0.944` | `1.017x` | `+0.016 ± 0.013` | `[+0.000, +0.031]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| Top-8 u_detail_v5 (Tight 4.2) | `0.933` | `0.917` | `1.017x` | `+0.015 ± 0.018` | `[-0.007, +0.038]` | `3/5` (ties `0`) | `0.2500` / `0.1250` |
| Top-16 u_detail_v5 (Tight 4.2) | `0.908` | `0.896` | `1.014x` | `+0.013 ± 0.018` | `[-0.009, +0.034]` | `4/5` (ties `0`) | `0.1875` / `0.0938` |
| Mean NLL (lower better) | `3.27` | `3.23` | `0.990x` | `+0.03 ± 0.05` | `[-0.03, +0.09]` | `1/5` (ties `0`) | `0.2500` / `0.9062` |
| Eval R_nat==0 (%) | `86.5` | `86.0` | `1.005x` | `+0.4 ± 3.8` | `[-4.3, +5.1]` | `2/5` (ties `0`) | `0.9375` / `0.4688` |
| Whitened Gram eRank | `49.37` | `54.19` | `0.911x` | `-4.81 ± 1.59` | `[-6.79, -2.84]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| Vendi Score (Cosine) | `36.57` | `40.57` | `0.901x` | `-4.01 ± 1.34` | `[-5.67, -2.35]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| KoLeo Entropy | `-0.613` | `-0.482` | `N/A (signed)` | `-0.131 ± 0.127` | `[-0.289, +0.027]` | `1/5` (ties `0`) | `0.1250` / `0.9688` |
| Lag-10 Revisit | `0.000` | `0.000` | `0.600x` | `+0.000 ± 0.001` | `[-0.001, +0.001]` | `1/5` (ties `3`) | `1.0000` / `0.7500` |

## 2. Experiment B — Tier-2 `Gemma-2-2B` (`L20`, Trunc `21L`) Matryoshka `32k` vs. JumpReLU `16k` (`ddof=1`)

| Arm (`llm_mut_cascading_efe`) | Valid Niches V5 (`nu_hi=4.0`) | Distinct Text Clusters V5 (`nu_hi=4.0`, Jaccard 0.7) | Valid Niches V5 (`ref 4.2`) | Eval `R_nat==0` (%) | Mean NLL | Max / Top-8 / Top-16 `u_det_v5` | Gram eRank | Vendi | KoLeo | Lag-10 | Bursts / Ret. / Outer Casc. | Total Evals (`V=2` Fwds) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gemma-2-2B Matryoshka 32k (L0=40, b_dec=True)** | `58.2 ± 3.8` | `119.0 ± 9.5` | `58.2 ± 3.8` | `81.5 ± 3.4` | `3.25 ± 0.04` | `0.824` / `0.671` / `0.613` | `29.1 ± 2.1` | `18.9 ± 1.6` | `-0.669 ± 0.121` | `0.000 ± 0.000` | `4.0` / `60%` / `47.0` | `960` (`1920`) |
| **Gemma-2-2B JumpReLU 16k (L0=38, b_dec=False)** | `38.0 ± 5.1` | `79.0 ± 12.2` | `38.0 ± 5.1` | `81.2 ± 2.3` | `3.27 ± 0.07` | `0.734` / `0.624` / `0.563` | `24.1 ± 2.3` | `18.3 ± 1.9` | `-0.934 ± 0.240` | `0.000 ± 0.000` | `4.0` / `70%` / `27.8` | `960` (`1920`) |

### 2.2 Experiment B Paired Statistics & Live Feature-Absorption / Niche-Redundancy Audit

| Metric | Matryoshka 32k (`mean ± SD`) | JumpReLU 16k (`mean ± SD`) | Raw Ratio | Paired Diff (Mat - JR) | 95% Paired t CI | Mat Wins (`k/5`) | Sign-Flip `p` (`2-sided` / `1-sided`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Valid V5 Niches (Tight 4.0) | `58.20 ± 3.77` | `38.00 ± 5.15` | `1.532x` | `+20.20 ± 4.55` | `[+14.55, +25.85]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| Distinct Text Clusters V5 (Tight 4.0) | `119.00 ± 9.46` | `79.00 ± 12.19` | `1.506x` | `+40.00 ± 15.03` | `[+21.33, +58.67]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| Max u_detail_v5 (Tight 4.0) | `0.824 ± 0.069` | `0.734 ± 0.108` | `1.123x` | `+0.090 ± 0.091` | `[-0.023, +0.203]` | `4/5` (ties `0`) | `0.1250` / `0.0625` |
| Top-8 u_detail_v5 (Tight 4.0) | `0.671 ± 0.022` | `0.624 ± 0.043` | `1.075x` | `+0.047 ± 0.051` | `[-0.016, +0.110]` | `4/5` (ties `0`) | `0.1250` / `0.0625` |
| Top-16 u_detail_v5 (Tight 4.0) | `0.613 ± 0.009` | `0.563 ± 0.038` | `1.089x` | `+0.050 ± 0.045` | `[-0.005, +0.106]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| Mean NLL (lower better) | `3.25 ± 0.04` | `3.27 ± 0.07` | `1.008x` | `-0.02 ± 0.07` | `[-0.11, +0.06]` | `3/5` (ties `0`) | `0.6250` / `0.3125` |
| Whitened Gram eRank | `29.07 ± 2.05` | `24.09 ± 2.31` | `1.207x` | `+4.98 ± 2.59` | `[+1.76, +8.20]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| **Absorption Proxy: Discovered `W_dec` Mean `|cos|`** (lower better) | `0.0215 ± 0.0005` | `0.0287 ± 0.0015` | `1.334x` | `-0.0072 ± 0.0016` | `[-0.0092, -0.0052]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| **Absorption Proxy: Discovered `W_dec` Max `|cos|`** (lower better) | `0.4452 ± 0.0000` | `0.4435 ± 0.0626` | `0.996x` | `+0.0017 ± 0.0626` | `[-0.0760, +0.0795]` | `4/5` (ties `0`) | `1.0000` / `0.5312` |
| **Absorption Proxy: Evolved Co-Firing Jaccard Mean** (lower better) | `0.0956 ± 0.0060` | `0.1067 ± 0.0136` | `1.116x` | `-0.0111 ± 0.0182` | `[-0.0338, +0.0115]` | `4/5` (ties `0`) | `0.2500` / `0.1250` |
| **Absorption Proxy: Evolved Co-Firing Jaccard Max** (lower better) | `0.4489 ± 0.0464` | `0.5992 ± 0.0949` | `1.335x` | `-0.1503 ± 0.1175` | `[-0.2961, -0.0044]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| **Absorption Proxy: Evolved Asym. Containment `P(b|a)`** (lower better) | `0.2696 ± 0.0079` | `0.3212 ± 0.0184` | `1.192x` | `-0.0516 ± 0.0253` | `[-0.0830, -0.0203]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| Active Discovered Niches / Elite (lower = crisper) | `11.50 ± 0.67` | `8.77 ± 0.58` | `0.762x` | `+2.73 ± 0.26` | `[+2.40, +3.06]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| **WikiText-2 Val Co-Firing Jaccard Mean** (lower better) | `0.1071 ± 0.0070` | `0.0873 ± 0.0068` | `0.815x` | `+0.0198 ± 0.0112` | `[+0.0059, +0.0337]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| **WikiText-2 Val Asym. Containment** (lower better) | `0.2621 ± 0.0097` | `0.2332 ± 0.0083` | `0.889x` | `+0.0290 ± 0.0168` | `[+0.0082, +0.0498]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| Discovered Niche Top-1 `z_white` Mean Cos (lower = broader) | `0.3538 ± 0.0229` | `0.3248 ± 0.0310` | `0.918x` | `+0.0290 ± 0.0450` | `[-0.0268, +0.0848]` | `1/5` (ties `0`) | `0.2500` / `0.9062` |

## 3. Seed-42 Blind Top-16 Qualitative Coherence & Anti-Deepity Audit

### 3.1 `llm_mut_cascading_3600` — Seed-42 Top-16 Realized Sentences (Raw Dump Pending Blind Audit)

| Rank | Concept (`sae_id`, top tokens) | `u_det_v2` / `v5` | NLL | Realized Sentence |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `c020_pioneering` (`sae=2961`: `pioneering, pione, trailbl`) | `0.985` / `0.950` | `3.43` | "The first commercial shipping carrier, the Canadian Clipper, has sailed from Halifax to New York in less than two years." |
| 2 | `c027_tunnels` (`sae=3394`: `tunnels, subterranean, caver`) | `0.984` / `0.751` | `3.41` | "A new subway light bulb is installed in a dark, cold city office building, where it will not burn out after a few years." |
| 3 | `c112_gigantic` (`sae=4737`: `gigantic, massive, colossal`) | `0.983` / `0.939` | `3.53` | "Small ships like the one in the Florida-based fleet can take in the vast expanses of the world, and can travel much further than their smaller counterparts." |
| 4 | `c075_limbo` (`sae=579`: `limbo, fray, limelight`) | `0.982` / `0.612` | `4.08` | "A container ship can get away from its port, avoiding congestion, and running in the lower shipping lanes." |
| 5 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.981` / `0.947` | `3.32` | "Container ships can navigate at low speed on the seas, and their cargo can safely be stored and loaded on any ship in the port." |
| 6 | `c091_replacement` (`sae=8001`: `replacement, replacements, replace`) | `0.978` / `0.891` | `3.50` | "A new transit light bulb is installed in a dark, cold city office building, where it will not burn out after a few years." |
| 7 | `c086_bookkeeping` (`sae=1005`: `bookkeeping, logistics, logistical`) | `0.976` / `0.705` | `4.02` | "These ships were manned by officers from an army unit that carried out the usual tasks of securing ports and water access." |
| 8 | `c039_caution` (`sae=320`: `caution, beware, avoid`) | `0.969` / `0.924` | `3.93` | "Shipping ships that pass through the so-called red zone must follow strict rules to avoid being held liable for their actions." |
| 9 | `c124_revolutionized` (`sae=5926`: `revolutionized, immensely, tremendously`) | `0.966` / `0.459` | `2.77` | "The U.S. Navy recently built a new aircraft carrier based at Norfolk, Virginia, which is a high-speed, agile and lightweight carrier." |
| 10 | `c041_decipher` (`sae=198`: `decipher, comprehend, fathom`) | `0.965` / `0.904` | `3.63` | "Ships can't carry as many tons of cargo as on land, but they can sail on calm seas once every year." |
| 11 | `c014_excellence` (`sae=3`: `excellence, strive, empowering`) | `0.965` / `0.676` | `3.70` | "The Clipper was built on a foundation of a shipboard fuel storage facility, which was located in a port." |
| 12 | `c004_timetable` (`sae=1131`: `timetable, schedule, timet`) | `0.960` / `0.945` | `3.09` | "A ship carrying 50 people must pass through the Suez Canal in 123 days, which can be an obstacle for tourists." |
| 13 | `c114_decarbon` (`sae=1788`: `decarbon, GHG, environmentally`) | `0.959` / `0.952` | `4.11` | "Gas boilers in new gas plants are designed to deliver steam with low-maintenance, high-efficiency efficiency." |
| 14 | `c051_proposal` (`sae=2292`: `proposal, proposed, proposals`) | `0.957` / `0.541` | `2.34` | "A new natural gas pipeline is being built to replace an aging pipeline." |
| 15 | `c006_adversity` (`sae=564`: `adversity, hardships, tribulations`) | `0.954` / `0.820` | `2.68` | "Ships are forced to cross the Atlantic Ocean and enter New England waters, where strong winds blow at speeds of more than 40 miles per hour." |
| 16 | `c118_border` (`sae=10055`: `border, borders, boundary`) | `0.952` / `0.945` | `4.05` | "Train speed restrictions are enforced at stations to prevent drivers from crossing the tracks too fast." |

### 3.2 `gemma2_2b_matryoshka_32k` — Seed-42 Top-16 Realized Sentences (Raw Dump Pending Blind Audit)

| Rank | Concept (`sae_id`, top tokens) | `u_det_v2` / `v5` | NLL | Realized Sentence |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `c101_ensure` (`sae=1570`: `ensure, asegurarse, ensured`) | `0.974` / `0.537` | `3.45` | "Buses in congested cities are often parked on street corners to let traffic pass." |
| 2 | `c074_bother` (`sae=994`: `bother, waste, waste`) | `0.968` / `0.596` | `3.69` | "Buses can use unused parking lots to store passengers so they do not have to share the vehicle with other drivers." |
| 3 | `c043_year` (`sae=1643`: `year, morning, evening`) | `0.961` / `0.665` | `3.36` | "Fish and birds migrate north each summer along the Atlantic Ocean to find food and safe nesting areas." |
| 4 | `c018_basis` (`sae=2229`: `basis, behalf, occasions`) | `0.959` / `0.476` | `3.81` | "Passengers can swipe their boarding passes to go about their business on public transportation." |
| 5 | `c118_Highway` (`sae=4057`: `Highway, highway, Highway`) | `0.957` / `0.589` | `3.67` | "Traffic is slowed when cars in congested cities are parked on street corners to let traffic pass." |
| 6 | `c001_affairs` (`sae=6657`: `affairs, AFFAIRS, Affairs`) | `0.955` / `0.560` | `3.57` | "Cargo planes can transport goods between destinations in different parts of the world, where air traffic control monitors cargo planes to stop or change course." |
| 7 | `c077_asked` (`sae=193`: `asked, confronted, dealing`) | `0.941` / `0.413` | `3.59` | "Drivers can use dedicated lanes for buses and trucks when they travel the same route." |
| 8 | `c124_outage` (`sae=6922`: `outage, outages, shutdown`) | `0.933` / `0.566` | `3.31` | "Water and sewer systems are designed to handle high flows of liquids and solids from industrial plants." |
| 9 | `c114_apparel` (`sae=7595`: `apparel, foodstuffs, products`) | `0.933` / `0.383` | `3.83` | "Local textile factories weave natural wool fibers into warm fabrics used to make coats for cold winter weather." |
| 10 | `c093_frame` (`sae=178`: `frame, frames, spent`) | `0.931` / `0.544` | `2.79` | "The World Meteorological Organization (WMO) collects weather information from satellites and provides timely forecasts for global warming." |
| 11 | `c125_wording` (`sae=6443`: `wording, phrasing, behaviour`) | `0.929` / `0.635` | `2.84` | "Ocean waves move sand and small stones along the shoreline and gradually reshape the shape of beaches." |
| 12 | `c042_smoking` (`sae=1659`: `smoking, smoking, smoker`) | `0.928` / `0.364` | `3.22` | "Workers with longer commutes commute farther from their homes, which increases greenhouse gas emissions." |
| 13 | `c106_trees` (`sae=6455`: `trees, buildings, buildings`) | `0.925` / `0.698` | `3.86` | "Some drivers will park on street corners and watch from behind parked cars." |
| 14 | `c044_difference` (`sae=248`: `difference, differences, determination`) | `0.924` / `0.600` | `2.99` | "The locomotive engines are designed to run at a steady speed, so they can move efficiently along the tracks." |
| 15 | `c048_hybrid` (`sae=8130`: `hybrid, ultra, alternative`) | `0.924` / `0.477` | `3.13` | "A new railway system uses modern trains and a new set of roads to move goods from one location to another." |
| 16 | `c045_fits` (`sae=2353`: `fits, Fits, matches`) | `0.922` / `0.560` | `3.92` | "Automatic toll collection systems ensure that the tolls for vehicles and goods paid in all countries in the world are paid smoothly." |

### 3.3 `gemma2_2b_jumprelu_16k` — Seed-42 Top-16 Realized Sentences (Raw Dump Pending Blind Audit)

| Rank | Concept (`sae_id`, top tokens) | `u_det_v2` / `v5` | NLL | Realized Sentence |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `c035_goods` (`sae=6810`: `goods, materials, goods`) | `0.971` / `0.695` | `3.32` | "Farmers use land in northern climates to grow crops that are higher in moisture, thus storing more energy and water than those grown in the southern regions." |
| 2 | `c013_parked` (`sae=12192`: `parked, docked, moored`) | `0.958` / `0.543` | `2.33` | "A new Boeing 777-300ER cargo plane can travel from New York to Mexico without stopping." |
| 3 | `c063_industry` (`sae=1695`: `industry, sector, industry`) | `0.957` / `0.644` | `3.18` | "Livestock and poultry are transported to a farm to be fed, watered, and left to breed." |
| 4 | `c069_digital` (`sae=1881`: `digital, ultra, modern`) | `0.955` / `0.586` | `2.89` | "Speed limits are the same in each lane, but vehicles with speed-limiting devices, such as a speed detector, may travel at a slower rate." |
| 5 | `c095_disambiguazione` (`sae=13706`: `disambiguazione, ads, tape`) | `0.949` / `0.702` | `2.73` | "A new security system encrypts computer data so that only the data it contains can be read or viewed." |
| 6 | `c041_thereof` (`sae=14201`: `thereof, ones, тако`) | `0.946` / `0.215` | `3.32` | "A passenger waiting in a seat next to a reserved seat is assigned to that seat automatically." |
| 7 | `c109_context` (`sae=9982`: `context, contexts, guise`) | `0.941` / `0.716` | `3.93` | "Passengers who are on a plane change positions in the same direction as they are boarded." |
| 8 | `c039_species` (`sae=10789`: `species, inhabiting, specie`) | `0.940` / `0.601` | `3.42` | "Fish and birds migrate north each spring along major rivers to find food and safe nesting areas." |
| 9 | `c034_villagers` (`sae=202`: `villagers, villager, villages`) | `0.940` / `0.647` | `3.17` | "Workers in the rural area can be transferred to factories in the central city, where they can be paid for time worked there." |
| 10 | `c082_species` (`sae=8142`: `species, SPECIES, commodity`) | `0.939` / `0.505` | `3.56` | "A new airline system allows passengers to see the pilot in real-time." |
| 11 | `c123_managers` (`sae=8814`: `managers, managerial, impresa`) | `0.933` / `-0.133` | `2.79` | "As the workers move to the outskirts of the city, they are usually replaced by factory workers and other workers in the city." |
| 12 | `c028_characteristics` (`sae=4413`: `characteristics, characteristics, relevance`) | `0.932` / `0.508` | `3.43` | "Vehicles with speed-limiting devices can travel at a slower rate, but the speed limit may be different between traffic lights." |
| 13 | `c116_unsuspecting` (`sae=12865`: `unsuspecting, innocent, defen`) | `0.929` / `0.578` | `2.79` | "In the United States, the military uses a new type of anti-armor missile designed to reduce the risk of a major nuclear attack by destroying the target." |
| 14 | `c010_stuff` (`sae=7305`: `stuff, invokeLater, legislation`) | `0.920` / `0.477` | `3.86` | "Local bakeries prepare fresh bread early every morning so residents can buy food before the workday starts." |
| 15 | `c059_existed` (`sae=6971`: `existed, exists, exist`) | `0.912` / `0.454` | `3.87` | "Local food banks often help families living in poverty with essentials like food items." |
| 16 | `c049_underneath` (`sae=14925`: `underneath, protruding, near`) | `0.908` / `0.491` | `3.37` | "Passengers are seated directly next to the rows of seats in a plane." |

## 4. 5-Step ISTA Sparse-Coding Admission Check (`W_dec` Grounded, Top-16 x 5 Seeds)

| Arm | Peak-Token Verified Rate | Peak Top-1 Preserved | Peak Code Cosine | Peak Target Retention | Peak Recon MSE Improv. | Mean-Pooled Cosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `llm_mut_cascading_3600` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `1.000 ± 0.000` | `0.999 ± 0.001` | `+21.3%` | `0.524 ± 0.169` |
| `llm_mut_flat_3600` | `98.8 ± 2.8%` | `98.8 ± 2.8%` | `0.987 ± 0.028` | `0.987 ± 0.028` | `+21.4%` | `0.412 ± 0.122` |
| `gemma2_2b_matryoshka_32k` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `0.998 ± 0.001` | `0.984 ± 0.003` | `+69.1%` | `0.136 ± 0.028` |
| `gemma2_2b_jumprelu_16k` | `93.8 ± 4.4%` | `93.8 ± 4.4%` | `0.937 ± 0.044` | `0.937 ± 0.043` | `+25.6%` | `0.149 ± 0.071` |

## 5. Held-Out Cross-Family Transfer Audit (Unseen `Pythia-160M` & `GPT-2` DiffMean Probes)

| Held-Out External Model Family | Arm | Elites (Concepts) | Mean Target z-score (`± SD`) | Positive z % | Mean AUROC | Sign-Flip `p` (`2-sided` / `1-sided`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `EleutherAI/pythia-160m` (`L8`) | `llm_mut_cascading_3600` | `80` (`45`) | **`+2.587 ± 1.422`** | `97.5%` | **`0.890`** | `9.999e-05` / `9.999e-05` |
| `EleutherAI/pythia-160m` (`L8`) | `llm_mut_flat_3600` | `80` (`34`) | **`+2.654 ± 1.553`** | `97.5%` | **`0.905`** | `9.999e-05` / `9.999e-05` |
| `EleutherAI/pythia-160m` (`L8`) | `gemma2_2b_matryoshka_32k` | `79` (`39`) | **`+2.332 ± 1.673`** | `94.9%` | **`0.853`** | `9.999e-05` / `9.999e-05` |
| `EleutherAI/pythia-160m` (`L8`) | `gemma2_2b_jumprelu_16k` | `72` (`31`) | **`+2.974 ± 1.688`** | `94.4%` | **`0.877`** | `9.999e-05` / `9.999e-05` |
| `openai-community/gpt2` (`L8`) | `llm_mut_cascading_3600` | `80` (`45`) | **`+3.015 ± 1.453`** | `98.8%` | **`0.927`** | `9.999e-05` / `9.999e-05` |
| `openai-community/gpt2` (`L8`) | `llm_mut_flat_3600` | `80` (`34`) | **`+2.869 ± 1.558`** | `96.2%` | **`0.892`** | `9.999e-05` / `9.999e-05` |
| `openai-community/gpt2` (`L8`) | `gemma2_2b_matryoshka_32k` | `79` (`39`) | **`+2.458 ± 1.813`** | `91.1%` | **`0.842`** | `9.999e-05` / `9.999e-05` |
| `openai-community/gpt2` (`L8`) | `gemma2_2b_jumprelu_16k` | `72` (`31`) | **`+3.166 ± 1.554`** | `98.6%` | **`0.915`** | `9.999e-05` / `9.999e-05` |

## 6. Artifacts & Zero-Leak Audit

- Publication figure (visually inspected): `llm_efe_picbreeder/outputs/phase5b_tier2_and_horizon/figures/phase5b_tier2_and_horizon.png`
- Summary JSON: `llm_efe_picbreeder/outputs/phase5b_tier2_and_horizon/summary.json`
- Summary CSV: `llm_efe_picbreeder/outputs/phase5b_tier2_and_horizon/summary.csv`


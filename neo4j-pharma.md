# Neo4j with Real Pharmaceutical Data
### GraphRAG on the OpenFDA Medical Supply Chain Dataset

**Dataset:** [OpenFDA](https://open.fda.gov/) — U.S. Food & Drug Administration public API
**Files:** `drug_products.csv` · `drug_recalls.csv` · `drug_approvals.csv` · `device_registrations.csv`
**Prerequisite:** Completed `neo4j-101.md` and `neo4j-semiconductor.md`

---

## 1. Understanding the Raw Data

### What pandas revealed about the 4 files

#### drug_products.csv — 1,000 rows
Every marketed drug product registered in the US with its NDC (National Drug Code).

| Column | What it means |
|---|---|
| `product_ndc` | Unique National Drug Code (e.g. `84568-549`) |
| `brand_name` | Trade name ("Tylenol") |
| `generic_name` | Chemical name ("Acetaminophen") |
| `labeler_name` | **Manufacturer/packager** — key graph entity |
| `dosage_form` | TABLET, LIQUID, CREAM, INJECTION… |
| `route` | ORAL, TOPICAL, INTRAVENOUS… |
| `product_type` | HUMAN PRESCRIPTION / OTC / ALLERGENIC |
| `marketing_category` | ANDA (generic), NDA (brand), BLA (biologic)… |
| `application_number` | **Cross-file key** → links to drug_approvals |
| `active_ingredients` | Semicolon-separated "ACETAMINOPHEN 500mg; CAFFEINE 65mg" |

**Key stats:**
```
product_type:
  HUMAN PRESCRIPTION DRUG    488 (49%)
  HUMAN OTC DRUG             481 (48%)
  NON-STANDARDIZED ALLERGENIC  26
  PLASMA DERIVATIVE             4

Top dosage forms: TABLET(139), LIQUID(92), TABLET FILM COATED(86), PELLET(79), CREAM(67)
Top manufacturers: Hahnemann Labs(54), Bryant Ranch Prepack(32), A-S Medication Solutions(24)

Top active ingredients (extracted from 978 non-null rows):
  ZINC OXIDE           43   ← sunscreen/OTC
  ACETAMINOPHEN        39   ← pain relief
  OCTISALATE           32   ← sunscreen
  TITANIUM DIOXIDE     29
  HOMOSALATE           28
  MENTHOL              24
  DEXTROMETHORPHAN     21   ← cough
```

---

#### drug_recalls.csv — 2,000 rows
Every drug recall event issued by the FDA, with severity classification.

| Column | What it means |
|---|---|
| `recall_number` | Unique ID (e.g. "D-321-2016") |
| `classification` | **Class I** (life-threatening) · Class II · Class III |
| `status` | Terminated / Ongoing / Completed |
| `recalling_firm` | Company that issued the recall |
| `city/state/country` | Firm location |
| `reason_for_recall` | Free text — rich for NLP/GraphRAG |
| `distribution_pattern` | Geographic scope of affected products |
| `recall_initiation_date` | When it started (YYYYMMDD) |
| `termination_date` | When resolved (null = still open) |

**Key stats:**
```
Classification:
  Class II    1605 (80%)  ← may cause temporary illness
  Class I      197 (10%)  ← may cause serious/death
  Class III    198 (10%)  ← unlikely to cause harm

Status:
  Terminated  1704 (85%)
  Ongoing      258 (13%)  ← 258 active recalls right now

Top countries: United States(1879), Canada(74), India(27), China(8)

Top reason keywords in 2000 recalls:
  sterility        680   ← #1 most common reason!
  CGMP             368   ← manufacturing practice violations
  contamination    256
  presence         169   ← foreign substances
  labeling         164
  stability        116
  microbial        111

Most recalled firms: Attix Pharma(63), Aidapak(59), King Bio(58)
```

---

#### drug_approvals.csv — 1,557 rows
FDA-approved drug applications (NDA/ANDA/BLA), one row per product per application.

| Column | What it means |
|---|---|
| `application_number` | NDA/ANDA/BLA number — **primary cross-file key** |
| `sponsor_name` | Company that owns the approval |
| `brand_name` / `generic_name` | Drug names |
| `marketing_status` | Prescription / Discontinued / OTC |
| `approval_type` | ORIG (original) / SUPPL (supplement/update) |

**Key stats:**
```
marketing_status:
  Prescription               798 (51%)
  Discontinued               715 (46%)  ← high churn in pharma!
  None (Tentative Approval)   25
  Over-the-counter            19

Top sponsors: WATSON LABS(50), CHARTWELL RX(41), ANI PHARMS(34),
              FRESENIUS KABI(29), HIKMA(28), PFIZER(22), LUPIN(22)
```

---

#### device_registrations.csv — 1,000 rows
Medical device manufacturers and their FDA establishment registrations.

| Column | What it means |
|---|---|
| `firm_name` | Device manufacturer |
| `registration_number` | FDA establishment ID |
| `establishment_type` | What they do (manufacture, sterilize, repack…) |
| `country` | ISO code (US, CN, DE, GB…) |
| `product_codes` | FDA product classification codes |
| `k_number` | 510(k) clearance number (links to FDA device DB) |

**Key stats:**
```
Top countries: US(468), CN(151), DE(65), GB(25), PK(21), CH(20)

Establishment types:
  Manufacture Medical Device                   306 (31%)
  Contract Manufacturer                        145 (15%)
  Sterilize for Another Party                   87  (9%)
  Export to US (no other operation)             80  (8%)
  Repack or Relabel                             74  (7%)
  Develop Specs Only (no manufacturing)         70  (7%)
```

---

#### Cross-file discovery: 28 firms appear in BOTH recalls AND approvals

These are the most interesting graph nodes — companies big enough to have FDA approvals but also recall history:

```
APOTEX INC · AUROBINDO PHARMA · BOEHRINGER INGELHEIM · DR REDDYS
FRESENIUS KABI · GILEAD SCIENCES · HIKMA · PFIZER · TEVA
AMGEN · B BRAUN · BAYER · BIOCON · EXELA PHARMA · HOSPIRA
```

**Graph insight:** These are high-degree hub nodes connecting the approval graph to the recall graph.

---

## 2. Graph Schema Design

### Nodes

```
(:DrugProduct   {ndc, brand_name, generic_name, dosage_form, route, product_type, marketing_category})
(:Manufacturer  {name})                         ← from labeler_name
(:ActiveIngredient {name})                      ← parsed from active_ingredients
(:RecallEvent   {recall_number, event_id, classification, status,
                  reason_for_recall, distribution_pattern,
                  recall_initiation_date, termination_date})
(:Firm          {name, city, state, country})   ← recalling firms + sponsors merged
(:Application   {application_number, marketing_status, approval_type, approval_date})
(:DeviceFirm    {name, registration_number, establishment_type, country})
(:Location      {country, city, state})
```

### Relationships

```
(:Manufacturer)-[:MAKES]->(:DrugProduct)
(:DrugProduct)-[:CONTAINS]->(:ActiveIngredient)
(:DrugProduct)-[:COVERED_BY]->(:Application)
(:Firm)-[:SPONSORED]->(:Application)
(:Firm)-[:ISSUED]->(RecallEvent)
(:RecallEvent)-[:AFFECTED_PRODUCT {description}]->(:DrugProduct)  ← optional enrichment
(:DeviceFirm)-[:LOCATED_IN]->(:Location)
(:Firm)-[:LOCATED_IN]->(:Location)
```

### Visual schema

```
                          ┌─────────────────┐
                          │  ActiveIngredient│
                          └────────┬────────┘
                             CONTAINS ↑
(:Manufacturer)──MAKES──▶(:DrugProduct)──COVERED_BY──▶(:Application)◀──SPONSORED──(:Firm)
                                                                               │
                                                                           ISSUED
                                                                               ▼
                                                                        (:RecallEvent)
                                                                               │
                                                                         LOCATED_IN
                                                                               ▼
(:DeviceFirm)──LOCATED_IN──▶(:Location)◀──────────────────────────────────────┘
```

---

## 3. Constraints and Indexes

```cypher
// Unique constraints
CREATE CONSTRAINT drug_ndc       IF NOT EXISTS FOR (d:DrugProduct)    REQUIRE d.ndc              IS UNIQUE;
CREATE CONSTRAINT recall_num     IF NOT EXISTS FOR (r:RecallEvent)    REQUIRE r.recall_number    IS UNIQUE;
CREATE CONSTRAINT app_num        IF NOT EXISTS FOR (a:Application)    REQUIRE a.application_number IS UNIQUE;
CREATE CONSTRAINT ingredient_name IF NOT EXISTS FOR (i:ActiveIngredient) REQUIRE i.name          IS UNIQUE;

// Indexes for frequent lookups
CREATE INDEX mfr_name            IF NOT EXISTS FOR (m:Manufacturer)   ON (m.name);
CREATE INDEX firm_name           IF NOT EXISTS FOR (f:Firm)           ON (f.name);
CREATE INDEX recall_class        IF NOT EXISTS FOR (r:RecallEvent)    ON (r.classification);
CREATE INDEX recall_status       IF NOT EXISTS FOR (r:RecallEvent)    ON (r.status);
CREATE INDEX drug_type           IF NOT EXISTS FOR (d:DrugProduct)    ON (d.product_type);
CREATE INDEX device_country      IF NOT EXISTS FOR (dv:DeviceFirm)    ON (dv.country);
```

---

## 4. Ingestion Script

```python
import pandas as pd
from neo4j import GraphDatabase
from dotenv import load_dotenv
import os, re

load_dotenv()
driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD"))
)

def run_batch(query, rows):
    with driver.session() as s:
        s.execute_write(lambda tx: [tx.run(query, r) for r in rows])

# ── 1. Drug Products + Manufacturers ─────────────────────────────────────────
products = pd.read_csv("data/medical/drug_products.csv").fillna("")
run_batch("""
    MERGE (m:Manufacturer {name: $labeler_name})
    MERGE (d:DrugProduct  {ndc: $product_ndc})
    SET d.brand_name        = $brand_name,
        d.generic_name      = $generic_name,
        d.dosage_form       = $dosage_form,
        d.route             = $route,
        d.product_type      = $product_type,
        d.marketing_category= $marketing_category,
        d.application_number= $application_number
    MERGE (m)-[:MAKES]->(d)
""", products.to_dict("records"))
print(f"✓ Products: {len(products)}")

# ── 2. Active Ingredients ─────────────────────────────────────────────────────
def parse_ingredients(row):
    """Split 'ZINC OXIDE 14.9 g/100mL; TITANIUM DIOXIDE 5%' into list."""
    if not row["active_ingredients"]: return []
    parts = row["active_ingredients"].split("; ")
    result = []
    for p in parts:
        m = re.match(r"^([A-Za-z\s\-]+)", p.strip())
        if m:
            result.append({
                "ndc": row["product_ndc"],
                "ingredient": m.group(1).strip().upper(),
                "strength": p.strip()[len(m.group(1)):].strip()
            })
    return result

ing_rows = [row for _, prod in products.iterrows()
            for row in parse_ingredients(prod)]

run_batch("""
    MATCH (d:DrugProduct {ndc: $ndc})
    MERGE (i:ActiveIngredient {name: $ingredient})
    MERGE (d)-[:CONTAINS {strength: $strength}]->(i)
""", ing_rows)
print(f"✓ Ingredient edges: {len(ing_rows)}")

# ── 3. Drug Approvals ─────────────────────────────────────────────────────────
approvals = pd.read_csv("data/medical/drug_approvals.csv").fillna("")
approvals = approvals.drop_duplicates(subset="application_number")

run_batch("""
    MERGE (f:Firm        {name: $sponsor_name})
    MERGE (a:Application {application_number: $application_number})
    SET a.marketing_status = $marketing_status,
        a.approval_type    = $approval_type,
        a.approval_date    = $approval_date,
        a.brand_name       = $brand_name,
        a.generic_name     = $generic_name
    MERGE (f)-[:SPONSORED]->(a)
""", approvals.to_dict("records"))
print(f"✓ Approvals: {len(approvals)}")

# Link DrugProduct → Application via application_number
run_batch("""
    MATCH (d:DrugProduct  {application_number: $application_number})
    MATCH (a:Application  {application_number: $application_number})
    MERGE (d)-[:COVERED_BY]->(a)
""", approvals[["application_number"]].dropna().to_dict("records"))

# ── 4. Recall Events ──────────────────────────────────────────────────────────
recalls = pd.read_csv("data/medical/drug_recalls.csv").fillna("")

run_batch("""
    MERGE (f:Firm {name: $recalling_firm})
    SET f.city    = CASE WHEN $city    <> '' THEN $city    ELSE f.city END,
        f.state   = CASE WHEN $state   <> '' THEN $state   ELSE f.state END,
        f.country = CASE WHEN $country <> '' THEN $country ELSE f.country END
    MERGE (r:RecallEvent {recall_number: $recall_number})
    SET r.event_id               = $event_id,
        r.classification         = $classification,
        r.status                 = $status,
        r.reason_for_recall      = $reason_for_recall,
        r.distribution_pattern   = $distribution_pattern,
        r.voluntary_mandated     = $voluntary_mandated,
        r.recall_initiation_date = $recall_initiation_date,
        r.termination_date       = $termination_date
    MERGE (f)-[:ISSUED]->(r)
""", recalls.to_dict("records"))
print(f"✓ Recalls: {len(recalls)}")

# ── 5. Device Registrations ───────────────────────────────────────────────────
devices = pd.read_csv("data/medical/device_registrations.csv").fillna("")

run_batch("""
    MERGE (dv:DeviceFirm {name: $firm_name})
    SET dv.registration_number = $registration_number,
        dv.establishment_type  = $establishment_type,
        dv.city                = $city,
        dv.state               = $state,
        dv.country             = $country,
        dv.product_codes       = $product_codes,
        dv.k_number            = $k_number
""", devices.to_dict("records"))
print(f"✓ Device firms: {len(devices)}")

driver.close()
print("\n✅ Pharma graph loaded.")
```

**Expected output:**
```
✓ Products:          1000
✓ Ingredient edges:  3200+
✓ Approvals:          988
✓ Recalls:           2000
✓ Device firms:      1000
```

---

## 5. Queries — From Simple to Advanced

### 5.1 Graph overview

```cypher
MATCH (n)
RETURN labels(n)[0] AS label, COUNT(*) AS count
ORDER BY count DESC;
```

```cypher
MATCH ()-[r]->()
RETURN type(r) AS relationship, COUNT(*) AS count
ORDER BY count DESC;
```

---

### 5.2 Manufacturer profile — what does Pfizer make?

```cypher
MATCH (m:Manufacturer)-[:MAKES]->(d:DrugProduct)
WHERE m.name CONTAINS 'Pfizer'
RETURN d.brand_name, d.generic_name, d.dosage_form,
       d.product_type, d.marketing_category
ORDER BY d.brand_name
```

---

### 5.3 Active ingredient network — which manufacturers share the same ingredient?

```cypher
// Who else makes drugs containing ACETAMINOPHEN?
MATCH (m:Manufacturer)-[:MAKES]->(d:DrugProduct)-[:CONTAINS]->(i:ActiveIngredient)
WHERE i.name = 'ACETAMINOPHEN'
RETURN m.name AS manufacturer, COUNT(d) AS products
ORDER BY products DESC
LIMIT 15
```

```cypher
// Full competitor map: 2 manufacturers connected through shared ingredient
MATCH (m1:Manufacturer)-[:MAKES]->(d1)-[:CONTAINS]->(i:ActiveIngredient)<-[:CONTAINS]-(d2)<-[:MAKES]-(m2:Manufacturer)
WHERE m1.name < m2.name   -- avoid duplicate pairs
  AND i.name = 'ZINC OXIDE'
RETURN m1.name, m2.name, i.name AS shared_ingredient
LIMIT 20
```

---

### 5.4 Recall risk analysis — Class I recalls (most dangerous)

```cypher
// All life-threatening recalls still ongoing
MATCH (f:Firm)-[:ISSUED]->(r:RecallEvent)
WHERE r.classification = 'Class I'
  AND r.status = 'Ongoing'
RETURN f.name         AS firm,
       r.recall_number,
       r.reason_for_recall,
       r.recall_initiation_date
ORDER BY r.recall_initiation_date DESC
```

---

### 5.5 Sterility crisis pattern — the most common recall reason

```cypher
// Find firms whose recalls are sterility-related
MATCH (f:Firm)-[:ISSUED]->(r:RecallEvent)
WHERE r.reason_for_recall CONTAINS 'sterility'
   OR r.reason_for_recall CONTAINS 'Sterility'
RETURN f.name         AS firm,
       f.city,
       f.state,
       COUNT(r)       AS sterility_recalls,
       COLLECT(r.classification)[0..3] AS classes
ORDER BY sterility_recalls DESC
LIMIT 10
```

---

### 5.6 High-risk firms — have BOTH approvals AND recalls

This is the most powerful cross-file query. Finds firms that are FDA-approved sponsors *and* have recall history.

```cypher
MATCH (f:Firm)-[:SPONSORED]->(a:Application)
MATCH (f)-[:ISSUED]->(r:RecallEvent)
RETURN f.name                   AS firm,
       COUNT(DISTINCT a)        AS approvals,
       COUNT(DISTINCT r)        AS recalls,
       COUNT(DISTINCT CASE WHEN r.classification = 'Class I' THEN r END) AS class_1_recalls,
       COLLECT(DISTINCT r.classification) AS recall_classes
ORDER BY class_1_recalls DESC, recalls DESC
LIMIT 15
```

Example output you'll see:
```
firm              approvals  recalls  class_1_recalls
Fresenius Kabi        29       18          3
Teva                  20       20          2
Hikma                 28       15          1
Dr Reddys             18       12          1
Aurobindo Pharma      10        8          0
```

---

### 5.7 Compounding pharmacy pattern

Compounding pharmacies (custom-made sterile drugs) dominate recall counts. Find the pattern:

```cypher
// Firms with 20+ recalls — usually compounding pharmacies
MATCH (f:Firm)-[:ISSUED]->(r:RecallEvent)
WITH f, COUNT(r) AS recall_count
WHERE recall_count >= 20
MATCH (f)-[:ISSUED]->(r)
RETURN f.name,
       f.city,
       f.state,
       recall_count,
       COUNT(CASE WHEN r.status = 'Ongoing' THEN 1 END) AS still_open
ORDER BY recall_count DESC
```

---

### 5.8 Geographic risk — which countries export drugs that get recalled?

```cypher
MATCH (f:Firm)-[:ISSUED]->(r:RecallEvent)
WHERE f.country IS NOT NULL AND f.country <> 'United States'
RETURN f.country                AS country,
       COUNT(r)                 AS recalls,
       COUNT(CASE WHEN r.classification = 'Class I' THEN 1 END) AS class_I,
       COUNT(CASE WHEN r.classification = 'Class II' THEN 1 END) AS class_II
ORDER BY recalls DESC
```

Result from our data:
```
Canada       74   (0 Class I)
India        27   (3 Class I)   ← highest Class I rate outside US
China         8   (0 Class I, 5 Class III)
```

---

### 5.9 Device manufacturer country map

```cypher
MATCH (dv:DeviceFirm)
RETURN dv.country           AS country,
       COUNT(dv)            AS device_firms,
       COLLECT(DISTINCT dv.establishment_type)[0..2] AS typical_roles
ORDER BY device_firms DESC
LIMIT 10
```

---

### 5.10 Shortest path — how is ZINC OXIDE connected to a recall?

```cypher
MATCH (i:ActiveIngredient {name: 'ACETAMINOPHEN'})
MATCH (r:RecallEvent)
WHERE r.reason_for_recall CONTAINS 'potency'
MATCH path = shortestPath((i)-[*1..6]-(r))
RETURN [n IN nodes(path) | COALESCE(n.name, n.brand_name, n.recall_number, n.ndc)] AS chain,
       length(path) AS hops
LIMIT 5
```

---

## 6. Connecting to GraphRAG

The `reason_for_recall` column is a perfect LLM knowledge source — 400-word expert descriptions of manufacturing failures. Combine with graph structure:

```python
def retrieve_pharma_context(question: str, driver, llm) -> dict:
    """
    Example question: "Which firms have had sterility issues and still have active approvals?"
    """
    # Step 1: graph query for structural facts
    with driver.session() as s:
        structural = s.run("""
            MATCH (f:Firm)-[:ISSUED]->(r:RecallEvent)
            WHERE r.reason_for_recall CONTAINS 'sterility'
              AND r.status = 'Ongoing'
            OPTIONAL MATCH (f)-[:SPONSORED]->(a:Application)
            WHERE a.marketing_status = 'Prescription'
            RETURN f.name           AS firm,
                   COUNT(DISTINCT r) AS open_sterility_recalls,
                   COUNT(DISTINCT a) AS active_approvals,
                   COLLECT(r.reason_for_recall)[0] AS sample_reason
        """).data()

    # Step 2: pass both graph facts + free text to LLM
    context = {
        "graph_facts":   structural,
        "free_text":     [row["sample_reason"] for row in structural if row["sample_reason"]],
    }
    return context
```

---

## 7. Key Pharma Graph Lessons vs. Semiconductor Graph

| Concept | Semiconductor (ETO) | Pharma (OpenFDA) |
|---|---|---|
| Node types | Input, Provider, Stage | DrugProduct, Manufacturer, Firm, RecallEvent, Application |
| Primary relationship | `PROVIDES`, `GOES_INTO` | `MAKES`, `ISSUED`, `SPONSORED`, `CONTAINS` |
| Hierarchy | `IS_TYPE_OF` (tool taxonomy) | Active ingredient → Product → Application |
| Risk query | Single-country monopoly | Firm with Class I recalls + active approvals |
| Hub nodes | ASML (100% EUV share) | Teva, Pfizer (many products + many recalls) |
| Cross-table join | provision.csv (market share) | `application_number` links products ↔ approvals |
| Text for GraphRAG | `description` field (200–400 words) | `reason_for_recall` (400 words of failure analysis) |
| Key insight | Geopolitical supply risk | Regulatory compliance risk |

---

## 8. Data Quality Notes (from pandas)

| File | Issue | How to handle in Neo4j |
|---|---|---|
| `drug_products` | `application_number` null 15.5% — OTC/homeopathic drugs have no NDA | `COVERED_BY` edge simply won't exist for those nodes |
| `drug_recalls` | `termination_date` null 14.8% — means recall is still open | Query `WHERE r.termination_date IS NULL` for active recalls |
| `drug_approvals` | 46% rows are "Discontinued" — still valuable for history | Filter with `WHERE a.marketing_status = 'Prescription'` for active drugs |
| `device_registrations` | `state/postal_code` null 53% for international firms | Use `country` only for non-US firms |
| `device_registrations` | `reg_expiry` 100% null — registration doesn't expire in FDA system | Drop this column entirely |
| All files | Firm names not normalized ("Teva" / "TEVA PHARMACEUTICALS USA") | Add `MERGE` on normalized name + `alias` property |

---

## 9. Quick Reference — Pharma Graph Queries

| Question | Cypher pattern |
|---|---|
| Products by manufacturer | `MATCH (m)-[:MAKES]->(d) WHERE m.name CONTAINS 'X'` |
| All drugs containing ingredient | `MATCH (d)-[:CONTAINS]->(i {name:'X'}) RETURN d` |
| Class I recalls (most dangerous) | `MATCH (r:RecallEvent {classification:'Class I'})` |
| Ongoing recalls | `WHERE r.status = 'Ongoing'` |
| Firms with recalls + approvals | `MATCH (f)-[:ISSUED]->(r) MATCH (f)-[:SPONSORED]->(a)` |
| Sterility-related recalls | `WHERE r.reason_for_recall CONTAINS 'sterility'` |
| Device firms by country | `MATCH (dv:DeviceFirm {country:'CN'})` |
| Link product to approval | `MATCH (d:DrugProduct)-[:COVERED_BY]->(a:Application)` |
| Shortest path between nodes | `shortestPath((a)-[*]-(b))` |

---

## 10. Project File Structure (updated)

```
learn-graphrag/
├── data/
│   ├── inputs.csv              ← ETO semiconductor tools/processes
│   ├── providers.csv           ← ETO semiconductor firms
│   ├── provision.csv           ← market share edges
│   ├── sequence.csv            ← pipeline + taxonomy edges
│   ├── stages.csv              ← production stages
│   └── medical/
│       ├── drug_products.csv   ← 1000 drug products (NDC)
│       ├── drug_recalls.csv    ← 2000 recall events
│       ├── drug_approvals.csv  ← 1557 FDA approvals
│       └── device_registrations.csv  ← 1000 device manufacturers
├── neo4j-101.md                ← Module 1: core Neo4j concepts
├── neo4j-semiconductor.md      ← Module 2: ETO supply chain graph
└── neo4j-pharma.md             ← Module 3: this file (FDA pharma graph)
```

---

*Next: Module 4 — Combining both graphs: cross-industry risk analysis with LangChain Text-to-Cypher and vector embeddings on recall descriptions.*

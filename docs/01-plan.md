# 01 — Plan

**Τρέχουσα φάση: καμία — οι φάσεις 0–8 ολοκληρώθηκαν και το project είναι σε παύση (paused) από τον Αύγουστο 2026.** Ενημέρωσε αυτή τη γραμμή όταν εγκρίνεται κάθε φάση.

## Φάση 0 — Foundations — Ολοκληρωμένη (2026-07-23)

Repo scaffold, `uv` env, ruff + pytest + pre-commit, config σε `conf/`, logging, Makefile με targets (`make ingest`, `make dbt`, `make features`, `make train`, `make app`).

Υλοποιήθηκε: `pyproject.toml`/`uv.lock`, `.pre-commit-config.yaml`, `conf/base.yml`, `src/common/{config,logging}.py`, `Makefile`, `tests/test_config.py`, `tests/test_logging.py`, `tests/test_crime_taxonomy.py`. Το `make setup && make test` περνάει — επιβεβαιώθηκε μέσω των υποκείμενων `uv` commands, όχι μέσω του ίδιου του `make`, γιατί το binary δεν ήταν εγκατεστημένο στο dev sandbox αυτής της συνεδρίας. Αξίζει να ξαναεπιβεβαιωθεί μέσα από το πραγματικό Makefile σε πραγματικό dev περιβάλλον. Τίποτα από αυτά δεν έχει committed ακόμα — το commit είναι στη διακριτική ευχέρεια του χρήστη.

Acceptance: `make setup && make test` περνάει σε καθαρό clone. Περνάει.

Το DuckDB αρχείο δεν δημιουργήθηκε στη Φάση 0 (κανόνας 9, YAGNI — δεν υπήρχε ακόμα κανένας caller). Η δημιουργία του μεταφέρεται ρητά στη Φάση 1 (Ingestion), όπου το ingestion pipeline γράφει πρώτη φορά σε αυτό.

### Εκτός scope Φάσης 0

Τα παρακάτω δεν έγιναν στη Φάση 0. Αν φανούν απαραίτητα αναδρομικά, αυτό είναι ένδειξη over-engineering — προτείνονται, δεν υλοποιούνται εκ των υστέρων:

- Docker / docker-compose
- CI/CD deployment (lint+test σε PR μόνο, και αυτό στη Φάση 6)
- Abstract base classes ή interfaces για components που δεν υπάρχουν
- Πακέτα του stack που δεν χρειάζονταν ακόμα — dbt, prefect, lightgbm, mlflow, streamlit μπαίνουν στα dependency groups των φάσεων τους
- Placeholder modules με `pass` ή `TODO`
- Οτιδήποτε άγγιζε δεδομένα
- Το DuckDB αρχείο (βλ. σημείωση πάνω — μεταφέρθηκε στη Φάση 1)

Η Φάση 0 ήταν, με μια πρόταση: uv env + Makefile + conf/ + logging + τα πρώτα tests. Τίποτα άλλο.

## Φάση 1 — Ingestion (Bronze)

Εδώ γίνεται η πρώτη δημιουργία του DuckDB warehouse αρχείου (μεταφέρθηκε από τη Φάση 0, βλ. σημείωση εκεί) — το ingestion pipeline είναι ο πρώτος πραγματικός caller.

Full snapshot, όχι incremental (ADR-003). Το dataset `2nrs-mtv8` ("Crime Data from 2020 to 2024") έχει παγώσει: η LAPD ολοκλήρωσε μετάβαση σε NIBRS στις 7/3/2024 και το παλιό RMS δεν δέχεται πλέον εγγραφές (βλ. ADR-003, §Data provenance and discontinuity). Δεν υπάρχει, και δεν θα υπάρξει ποτέ, νεότερη γραμμή να «συλλάβει» ένα incremental watermark — κάθε pull φέρνει το ίδιο, οριστικά κλεισμένο σύνολο. Ένα incremental watermark mechanism (`_ingestion_log`, "φέρε μόνο ό,τι άλλαξε από το τελευταίο pull") θα ήταν απλά νεκρός κώδικας: το μονοπάτι του δεν εκτελείται ποτέ σε πραγματικές συνθήκες, αντίθετο στον κανόνα 9 (YAGNI). Αναβάλλεται ρητά, δεν υλοποιείται τώρα. Αν ξαναχρειαστεί (νέο ενεργό dataset, άλλη πόλη, ή μελλοντικό NIBRS-συμβατό feed με σωστή χωρική ανάλυση), γίνεται με νέο ADR όταν υπάρχει πραγματικός caller, όχι προκαταβολικά.

Socrata client για το LAPD dataset `2nrs-mtv8`, με:
- full snapshot pull — κάθε τρέξιμο φέρνει ολόκληρο το dataset, χωρίς watermark/incremental λογική
- pagination + retry/backoff (χρειάζονται ούτως ή άλλως για ~1M γραμμές σε ένα pull, ανεξάρτητα από incremental ή όχι)
- Pandera schema validation στην είσοδο
- εγγραφή σε Parquet, partitioned by `ingest_date`, immutable. Το partitioning εδώ δεν δικαιολογείται από φρεσκάδα (δεν υπάρχει «νεότερο» να διαχωριστεί), αλλά από το as-of reconstruction του ADR-003 §A1/A4: αν ποτέ τρέξει δεύτερο pull (π.χ. επιβεβαίωση ότι το dataset παραμένει αμετάβλητο, ή μελλοντική επέκταση), κάθε ingest_date διατηρεί το δικό του ακέραιο snapshot, ώστε το `int_reporting_triangle` να μπορεί να ξεχωρίσει ποια εγγραφή ήρθε από ποιο pull — lineage, όχι incremental merge λογική

Acceptance:

1. **Reproducibility ανά batch** (χειροκίνητη επαλήθευση μία φορά, όχι pytest — απαιτεί δύο πραγματικά API pulls, θα έσπαγε τον κανόνα "tests χωρίς δίκτυο"). Δύο διαδοχικά πραγματικά τρεξίματα (ίδια ή διαφορετική `ingest_date`) παράγουν το καθένα νέο `batch_id` με row count ίσο με το συνολικό μέγεθος του dataset. Κανένα batch δεν αντικαθίσταται ποτέ. Αν δύο pulls γίνουν την ίδια ημέρα, υπάρχουν δύο πλήρη batches κάτω από το ίδιο `ingest_date` — αναμενόμενο, όχι διπλασιασμός δεδομένων, αφού κάθε batch είναι ανεξάρτητο πλήρες snapshot, όχι incremental delta. Το αποτέλεσμα καταγράφεται σε `reports/ingestion/`. Το `bronze_incidents` view (§2 του πλάνου Φάσης 1) επιστρέφει συνεπώς N × dataset μετά από N pulls — by design· βλ. αντίστοιχη προσθήκη στη Φάση 2 παρακάτω.
2. **Ακεραιότητα εντός batch.** Κάθε batch περνάει όλους τους παρακάτω structural checks πριν γραφτεί: (α) όλες οι στήλες του ADR-003 §B3 παρούσες, (β) row_count > 0, (γ) row_count εντός του `expected_row_count` του `conf/ingestion.yml` (τρέχον εύρος 950.000–1.050.000, αγκυρωμένο στο 1.004.847 του ADR-003), (δ) accumulated row count == `$select=count(1)`, (ε) `COUNT(DISTINCT dr_no) == row_count` — πιάνει pagination που επιστρέφει διπλότυπα/παραλείψεις με σωστό συνολικό άθροισμα (π.χ. retry στη μέση σελίδας). Οι (δ) και (ε) επιβεβαιώνουν εσωτερική συνέπεια, όχι ορθότητα — ένα άδειο ή αυθαίρετα κομμένο pull τους περνάει και τους δύο. Ο (γ) είναι ο μόνος έλεγχος με εξωτερική άγκυρα, και για αυτόν ακριβώς τον λόγο δεν παραλείπεται ποτέ. Αποτυχία σε οποιονδήποτε από τους παραπάνω σημαίνει ότι το batch δεν γράφεται.
3. **Sanity-check gate.** Η Φάση 1 δεν θεωρείται ολοκληρωμένη μέχρι να έχει εκτελεστεί ένα πραγματικό API pull και το sanity check (§7 του πλάνου Φάσης 1) να έχει τρέξει πάνω σε αυτό το batch και να έχει περάσει (<1% απόκλιση σε σύνολο και ανά κατηγορία έναντι `reference/source/Crime-Data-LAPD.csv`), με το report committed στο `reports/ingestion/`. Απόκλιση >1% δεν σημαίνει "ξανατρέξε μέχρι να περάσει" — σημαίνει ότι κάτι άλλαξε στην πηγή, και απαιτείται διερεύνηση (πιθανός επανυπολογισμός των ποσοστών ADR-002 πριν προχωρήσει η Φάση 2).

Το bronze δεν τροποποιείται ποτέ αναδρομικά.

Πύλη που μπλοκάρει: sanity check API vs reference CSV. Μετά το πρώτο πραγματικό API full-snapshot pull, σύγκριση πλήθους γραμμών συνολικά και ανά κατηγορία (ADR-002 mapping) με το τοπικό `reference/source/Crime-Data-LAPD.csv` (vintage 2025-01-17). Αναμενόμενη απόκλιση ~0-1% (πιθανές μικρές retro-edits της LAPD ακόμα και σε "κλειστό" dataset). Αν η απόκλιση σε πλήθος γραμμών ή σε κατανομή κατηγοριών ξεπερνά το 1%, η φάση δεν θεωρείται ολοκληρωμένη — σταμάτα και ανάφερε, γιατί τα ποσοστά ADR-002/ADR-003 χρειάζονται επανυπολογισμό πριν προχωρήσει οτιδήποτε άλλο.

## Φάση 2 — Warehouse (Silver + Gold, dbt)

```
staging/       stg_lapd_incidents        typing, renaming, 1:1 με bronze
intermediate/  int_incidents_cleaned     dedup, bbox filter, invalid coords,
                                         date reconciliation (rptd vs occurred)
               int_crime_taxonomy        140 codes → 3+1 groups
               int_reporting_triangle    (h3_cell, date_occ, date_rptd, n) —
                                         βλ. ADR-003 §Α1. Πηγή αλήθειας για
                                         κάθε as-of view της Φάσης 3.
marts/         dim_h3_cell               h3_index, centroid, dist_to_downtown
               dim_date                  calendar + holidays
               fct_incident              grain: 1 row = 1 incident
               panel_cell_day            grain: 1 row = (h3_cell, date) ← ο σκληρός
```

Σημείωση που πρέπει να μείνει ορατή: το `bronze_incidents` επιστρέφει N × dataset μετά από N pulls (Φάση 1, §2). Κάθε dbt staging model που διαβάζει από `bronze_incidents` φιλτράρει ρητά σε ένα συγκεκριμένο `batch_id`, ποτέ `SELECT *` απευθείας πάνω στο view — το `stg_lapd_incidents` είναι το σημείο όπου γίνεται αυτή η επιλογή. Το ενεργό `batch_id` είναι καρφωμένη τιμή σε config, όχι υπολογισμένο "το πιο πρόσφατο" — η αλλαγή batch είναι ρητή, εκδοχική ενέργεια (κανόνας 7). Η ακριβής θέση/μηχανισμός ορίζεται στη Φάση 2, όταν υπάρχει πραγματικός caller· εδώ κλειδώνεται μόνο ότι δεν επιτρέπεται implicit "latest".

Το `panel_cell_day` απαιτεί cross join `dim_h3_cell × dim_date` και left join των μετρήσεων. Δώσε προσοχή στη μνήμη — DuckDB το χειρίζεται, αλλά χρειάζεται σωστό ordering.

Acceptance:
- `dbt build` πράσινο, ≥ 25 tests
- singular tests: καμία συντεταγμένη εκτός LA bbox, καμία μελλοντική ημερομηνία, `SUM(panel.count) == COUNT(fct_incident)` ± φιλτραρισμένα κελιά
- `fct_incident` αποκλείει `int_crime_taxonomy.category = 'excluded'` δομικά, με `INNER JOIN` περιορισμένο σε μη-excluded κατηγορίες — όχι `LEFT JOIN` + `WHERE` φίλτρο που μπορεί να ξεχαστεί. Το `int_crime_taxonomy` (Φάση 2, προηγούμενο σε αυτή τη λίστα) κρατά όλες τις 140 γραμμές, excluded συμπεριλαμβανομένων — το δομικό φιλτράρισμα γίνεται εδώ, στο σημείο όπου ένα incident αποκτά κατηγορία, ώστε το ADR-002 §3 (`y_total = y_violent + y_property + y_vehicle`, excluded ποτέ στο άθροισμα) να μην μπορεί να παραβιαστεί σιωπηρά. Το ίδιο `WHERE` επιβάλλει και το usable-range cutoff (`docs/00-problem-statement.md` §5, ADR-003 §A5 — «καμία μελλοντική ημερομηνία» της γραμμής παραπάνω σημαίνει αυτό, όχι σύγκριση με τη σημερινή ημερομηνία): `date_occ <= 2023-12-31`. Test: `COUNT(fct_incident) == COUNT(int_incidents_cleaned ⋈ non-excluded int_crime_taxonomy WHERE date_occ <= 2023-12-31)` (μετρημένο: 750.998, όχι το 861.735 του πλήρους non-excluded συνόλου χωρίς το cutoff), ξεχωριστό assert από το panel reconciliation παραπάνω.
- `dbt docs generate` παράγει το lineage graph
- εφαρμογή της ταξινόμησης `area_name`/`location`/`cross_street` (ήδη αποφασισμένη στο ADR-003 §B3 — δεν αποφασίζεται εκ νέου εδώ): `area_name` αποκλείεται ως admin-id proxy ανά §4· `location`/`cross_street` αποκλείονται ως engineering judgment (redundant έναντι lat/lon, χαμηλή γενικευσιμότητα, χαμηλό coverage). Το acceptance criterion της Φάσης 2 είναι να εφαρμοστεί σωστά στο `int_incidents_cleaned`, με σχόλιο που παραπέμπει στο ADR-003 §B3 — δεν περνάνε σιωπηρά ως "ήδη φαίνεται προφανές"

## Φάση 3 — Feature engineering

`src/features/` — καθαρές συναρτήσεις πάνω στο panel, καμία στο dbt. Lags, rollings, k-ring aggregations, Fourier terms, static cell features.

As-of κανόνας (ADR-003, δεσμευτικό, χωρίς εξαίρεση): κάθε lag, rolling, ή k-ring feature διαβάζει αποκλειστικά από μια as-of φιλτραρισμένη όψη του `int_reporting_triangle` (`WHERE date_rptd <= t`), ποτέ απευθείας από το `panel_cell_day`. Δεν υπάρχει λίστα "ποια features κάνουν as-of" — όλα κάνουν, πάντα, χωρίς εξαίρεση, ανεξάρτητα από το μέγεθος του lookback. Για k-ring features: το as-of φίλτρο εφαρμόζεται πριν το άθροισμα στους γείτονες, όχι μετά (βλ. ADR-003 §A1).

Acceptance:
- Test που επιβεβαιώνει ότι για κάθε feature column, η τιμή στη γραμμή (cell, t) δεν εξαρτάται από καμία γραμμή με date > t (γράφεται ως property test με shuffled future values — αν το feature αλλάξει, υπάρχει leakage)
- Property test as-of ≤ naive: η as-of τιμή ενός feature για ιστορική μέρα με γνωστό reporting lag είναι πάντα ≤ την naive (πλήρης γνώση) τιμή
- Κάθε feature έχει σχόλιο με την απάντηση στον κανόνα §4

## Φάση 4 — Baselines

Και τα πέντε (B0–B4), με το πλήρες evaluation harness και το rolling-origin backtest έτοιμα πριν εκπαιδευτεί οποιοδήποτε ML μοντέλο.

COVID-19 ablation (ADR-003, δεσμευτικό): τα baselines B1-B3 τρέχουν δύο φορές — μία με πλήρες train 2020-2022, μία με train 2021-2022 (2020 αφαιρεμένο) — και τα δύο αξιολογούμενα στο ίδιο 2023 backtest. Καταγράφεται αν η αφαίρεση του 2020 βελτιώνει, χειροτερεύει, ή δεν αλλάζει αισθητά την απόδοση. Το αποτέλεσμα καθορίζει (Φάση 5, όχι τώρα) αν αξίζει το ίδιο πείραμα για το LightGBM.

Cold-start exclusion (ADR-006, δεσμευτικό): οι πρώτες 364 ημερολογιακές ημέρες του train window (2020-01-01 → 2020-12-30) αποκλείονται από κάθε training set — όλα τα baselines B0-B4 και τα μοντέλα της Φάσης 5, ίδιο όριο παντού, όχι ανά μοντέλο. Ο λόγος: τα μεγαλύτερα lookback features (`lag_364`, `roll_*_91`) έχουν δομικά ελλιπές ιστορικό σε αυτό το παράθυρο (σταθερός denominator, μηδενικές τιμές λόγω απουσίας δεδομένων πριν το 2020-01-01, όχι πραγματικά μηδενικές ημέρες — βλ. `src/features/lags.py`/`rolling.py` docstrings). Δεν επηρεάζει το 2023 backtest (ήδη >2 έτη μετά το παράθυρο) ούτε το "χωρίς 2020" COVID ablation variant (ήδη ξεκινά μετά). Πλήρες σκεπτικό/εναλλακτικές στο ADR-006.

Acceptance: πίνακας αποτελεσμάτων B0–B4 σε `reports/baselines/`, με όλες τις μετρικές της §8 και mean ± std ανά fold, plus το B1-B3 with/without-2020 ablation σε ξεχωριστό πίνακα, plus ρητή επιβεβαίωση (σχόλιο στον κώδικα του dataset-assembly βήματος) ότι το cold-start παράθυρο (ADR-006) αποκλείστηκε από κάθε training set.

Η σειρά αυτή δεν είναι τυχαία: το harness γράφεται όσο δεν υπάρχει πίεση να «βγει» κάποιο νούμερο.

## Φάση 5 — Μοντέλα

LightGBM-Poisson + Negative Binomial GLM, Optuna tuning, MLflow tracking, SHAP interpretation, calibration analysis, fairness audit.

ADR πριν το Optuna. Το hyperparameter search space (ranges, sampler, αριθμός trials, objective) τεκμηριώνεται σε δικό του ADR πριν τρέξει οποιοδήποτε Optuna search — όχι αναδρομικά αφού βγουν αποτελέσματα.

Acceptance:
- σύγκριση με baselines στον ίδιο πίνακα, έλεγχος των 4 κριτηρίων του §9, γραπτό συμπέρασμα ακόμη κι αν είναι αρνητικό
- fairness audit (κατανομή flagged κελιών ανά census tract/demographic breakdown) ως acceptance criterion της φάσης, όχι ως προαιρετική δραστηριότητα μετά το μοντέλο
- train/serve consistency, μέρος 1 (ADR-003 §A4): η as-of feature-computation λογική γράφεται ως μία κοινή, εισαγόμενη συνάρτηση/module που το training pipeline καλεί απευθείας — όχι διπλωμένη λογική. Το ίδιο module πρέπει να είναι αυτό που θα καλέσει και το serving path στη Φάση 7. Το ρητό bit-for-bit test ολοκληρώνεται εκεί (δεν μπορεί να γραφτεί εδώ, πριν υπάρχει serving path) — βλ. Φάση 7

## Φάση 6 — Orchestration

Prefect flow: `ingest → dbt build → features → (weekly) retrain → publish`. Local scheduling. GitHub Actions για lint/test σε PR.

Acceptance: ένα `prefect deployment run` εκτελεί το end-to-end σε καθαρό DB.

## Φάση 7 — Streamlit app

Τρεις σελίδες, τίποτα παραπάνω:
1. Risk map — H3 choropleth για επιλεγμένη ημερομηνία + κατηγορία, με slider για k% κάλυψης και ζωντανό hit-rate
2. Cell drill-down — ιστορικό, πρόβλεψη, SHAP για το επιλεγμένο κελί
3. Model card — μετρικές, περιορισμοί, fairness audit, ηθικές προειδοποιήσεις

Acceptance:
- τρέχει από το registered MLflow model, όχι από pickle στο repo
- train/serve consistency, μέρος 2 (ADR-003 §A4): το serving path καλεί το ίδιο as-of feature-computation module με το training pipeline (Φάση 5, μέρος 1)· ρητό test που επιβεβαιώνει bit-for-bit ταυτόσημο feature vector training vs serving για το ίδιο (cell, date)

## Φάση 8 — Documentation

README στα Αγγλικά (για GitHub/recruiters), model card, ενημερωμένη μεθοδολογία, σύγκριση v1 vs v2 με τα νούμερα.

Comparability caveat (βλ. ADR-002): το `y_violent` περιλαμβάνει simple assault/battery (624/626) και brandish weapon (761) — codes εκτός UCR Part I violent. Κάθε σύγκριση PAI/PEI/hit-rate με νούμερα από τη βιβλιογραφία predictive policing πρέπει να αναφέρει ρητά αυτή τη διαφορά ορισμού, αλλιώς η σύγκριση είναι misleading (μεγαλύτερος, πυκνότερος target population → τυπικά καλύτερο PAI/PEI χωρίς να σημαίνει καλύτερο μοντέλο).

## Χρονισμός & προτεραιότητα

Φάσεις 0–5 = Στάδια 1+2 του αρχικού αιτήματος και είναι το must-have. Φάσεις 6–7 = Στάδιο 3. Η Φάση 8 δεν παραλείπεται.

Οι Φάσεις 1-2 προηγούνται σκόπιμα του ML: αν το pipeline χτιστεί μετά, όλο το feature engineering ξαναγράφεται.

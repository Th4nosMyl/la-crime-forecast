# ADR-009: Orchestration flow design + MLflow tracking/registry setup

- **Ημερομηνία:** 2026-08-06
- **Κατάσταση:** Accepted
- **Φάση:** 6

## Context

Το `docs/01-plan.md`'s Φάση 6 ζητά: "Prefect flow: ingest → dbt build → features → (weekly) retrain → publish. Local scheduling." Acceptance: ένα `prefect deployment run` εκτελεί το end-to-end σε καθαρό DB.

Τρία ζητήματα χρειάστηκαν ρητή απόφαση πριν τον κώδικα — τα δύο πρώτα συζητημένα/εγκεκριμένα με reviewer πριν την υλοποίηση, το τρίτο engineering finding κατά την υλοποίηση:

1. **MLflow tracking/registry ποτέ δεν υλοποιήθηκε στη Φάση 5.** Το `docs/01-plan.md:252` αναφέρει "MLflow tracking" στην πρόταση-εισαγωγή της Φάσης 5, αλλά τα ρητά acceptance bullets της Φάσης 5 δεν το απαίτησαν ποτέ — δεν υπήρχε κανένα `mlflow` dependency ή import πουθενά στο repo πριν από αυτή τη φάση, παρότι το docstring του `fit_final()` (`src/models/train/lgbm_poisson.py:184`) ήδη έγραφε "the one MLflow logs as the registered model". Η Φάση 7 όμως απαιτεί ρητά "τρέχει από το registered MLflow model" — άρα το registry setup πρέπει να υπάρχει πριν τη Φάση 7.
2. **Cadence: το πηγαίο dataset είναι παγωμένο (ADR-003).** Δεν υπάρχει πραγματικός λόγος για recurring/scheduled ingest — κάθε νέο pull φέρνει το ίδιο, οριστικά κλεισμένο σύνολο.
3. **Production fit window vs backtest fit windows.** Κανένα από τα 12 rolling-origin backtest folds (2023, ADR-007/§9) δεν φτάνει ποτέ ως `train_end` το usable data cutoff (`2023-12-31`, ADR-003 — κάθε fold εκπαιδεύει έως λίγο πριν το δικό του μηνιαίο eval window). Ένα production fit πάνω στο πλήρες usable range είναι επομένως, εξ ορισμού, ένα fit window που καμία backtest fold δεν αξιολόγησε ποτέ.

## Decision

Ένα Prefect flow (`flows/pipeline.py`'s `full_pipeline_flow`), ένα deployment, χωρίς αυτόματο cron schedule — manual/on-demand trigger. Η ρητή Acceptance της Φάσης 6 είναι ενικός ("ένα deployment run"), όχι δύο ξεχωριστά schedules. Ένα recurring-schedule μηχανισμό για ingest θα ήταν νεκρός κώδικας πάνω σε παγωμένο dataset. Το "(weekly)" στο `01-plan.md:276` διαβάζεται ως ένδειξη προτεινόμενου production cadence, όχι δεσμευτική απαίτηση δύο deployments.

Το MLflow tracking/registry setup μεταφέρεται ρητά στη Φάση 6 (όχι στη Φάση 7): `src/models/train/publish.py`'s `log_and_register()`, καλείται από το flow's `retrain_and_publish_task` για κάθε κατηγορία (`src/models/evaluate/backtest.py`'s `CATEGORIES` — βλ. παρακάτω), μετά από ένα `fit_final()` fit πάνω στο πλήρες usable-cutoff παράθυρο.

Production fit window: `train_end = 2023-12-31` (ADR-003's usable data cutoff, `src/models/train/publish.py`'s `PRODUCTION_TRAIN_END`) — ρητά διαφορετικό από κάθε backtest fold. Τα ήδη committed §9 backtest metrics (`reports/models/backtest_metrics.json`/`calibration_summary.json`) καταγράφονται στο MLflow run με explicit prefix `historical_backtest_` (π.χ. `historical_backtest_pai_at_5`) + tag `evaluation_type=historical_backtest_reference` + run-level note — ποτέ ως γυμνά `pai_at_5`, ώστε να μη διαβαστούν σαν φρέσκια αξιολόγηση αυτού του συγκεκριμένου fit. Καμία νέα held-out αξιολόγηση δεν υπολογίζεται (δεν υπάρχουν δεδομένα πέρα από το cutoff για να κρατηθούν έξω).

Μία πηγή αλήθειας για τις μοντελοποιημένες κατηγορίες: `src/models/evaluate/backtest.py`'s `_CATEGORIES` (`[None, "violent", "property", "vehicle"]`) μετονομάστηκε σε public `CATEGORIES` — `publish.py`/`flows/pipeline.py` το εισάγουν απευθείας. Κανένα registered model name/κατηγορία δεν ξαναγράφεται στο `conf/orchestration.yml`: το registered model name παράγεται προγραμματιστικά (`f"lgbm_poisson_{category or 'total'}"`).

MLflow παίρνει τα ήδη tuned hyperparameters, όχι νέο Optuna search. `retrain_and_publish_task` διαβάζει τα ήδη committed `reports/models/lgbm_tuned_params.json` (`best_params`/`n_estimators`, ADR-007's search, `category=None`/total-tuned) και τα περνάει σε `fit_final()` μέσω του ίδιου duck-typed `SimpleNamespace` stand-in που `src/models/evaluate/model_backtest.py`'s isolated-process path ήδη χρησιμοποιεί για το `study` argument — ποτέ δεν ξανατρέχει το ~3.6ωρο `run_search()` μέσα σε ένα orchestration run.

`mlflow.sklearn.log_model`, όχι `mlflow.lightgbm`: `fit_final()` επιστρέφει το sklearn wrapper (`lgb.LGBMRegressor`), όχι native `Booster`. Συνέπεια για Φάση 7: το serving path πρέπει να φορτώνει με `mlflow.sklearn.load_model`/`mlflow.pyfunc.load_model`, ποτέ `mlflow.lightgbm.load_model`.

## Δύο engineering findings κατά την υλοποίηση

Το πρώτο εύρημα ήταν διπλό, σχετικά με το ίδιο dependency:

1. `mlflow` (κάθε έκδοση έως 3.9.0) pin-άρει `pandas<3`, ασύμβατο με το ήδη υπάρχον, σκόπιμο `pandas==3.0.5` pin (`ingestion` group — δεμένο στα dtype semantics του `normalize_optional_columns()`, βλ. `pyproject.toml`). Λύση: `mlflow-skinny` αντί για `mlflow` (ίδιος publisher, όχι διαφορετικό εργαλείο) — δεν pin-άρει pandas καθόλου, περιλαμβάνει πλήρως λειτουργικό `mlflow.sklearn` (`log_model`/`load_model` επιβεβαιωμένα). Αποκλείει μόνο το ενσωματωμένο tracking-server UI (`mlflow ui`/`mlflow server`), που δεν είναι acceptance criterion πουθενά στο `01-plan.md` — τα runs/models παραμένουν πλήρως προσβάσιμα προγραμματιστικά (`MlflowClient`, `mlflow.search_runs`), ό,τι χρειάζεται η Φάση 6/7.
2. Το raw `file://` MLflow tracking store είναι maintenance-mode στην τρέχουσα mlflow (3.x) — αρνείται να αρχικοποιηθεί χωρίς ρητό, τεκμηριωμένα deprecated escape hatch (`MLFLOW_ALLOW_FILE_STORE=true`). Το Stack λέει "Tracking: MLflow (local file backend)" — διαβάζεται εδώ ως πρόθεση (τοπικό, χωρίς server/Docker, ένα self-contained artifact), όχι κυριολεκτική δέσμευση στο `file://` URI scheme. Απόφαση: sqlite (`conf/orchestration.yml`'s `mlflow_tracking_db: "data/mlflow/mlflow.db"`, resolved σε απόλυτο `sqlite:///...` URI από `publish.py`, ίδιο single-file-artifact pattern με το `data/warehouse.duckdb`). Απορρίφθηκε το escape hatch: θα κρατούσε θυσιάζοντας το ουσιαστικό — ένα ρητά "maintenance mode" flag είναι το ακριβές είδος κρυφού technical debt που σκάει σε μελλοντικό mlflow upgrade.

Παρεπόμενο εύρημα από το δεύτερο σημείο: `mlflow.sklearn.log_model`'s προεπιλεγμένο serialization format είναι πλέον `skops` (ασφαλές, όχι pickle), αλλά το default trusted-types allowlist του `skops` δεν περιλαμβάνει τα δικά του types του LightGBM (`lightgbm.basic.Booster`, `lightgbm.sklearn.LGBMRegressor`). Απόφαση: ρητό `serialization_format="cloudpickle"` στο `log_model()` call, αντί για hand-maintained trusted-types list που θα έπρεπε να ακολουθεί τις εσωτερικές αλλαγές του LightGBM API — αποδεκτό γιατί αυτό το module ποτέ δεν αποσειριοποιεί artifact τρίτου μέρους, μόνο ό,τι το ίδιο το `fit_final()` παρήγαγε.

Τρίτο εύρημα, ξεχωριστό: `ingest_task` δεν προωθεί ποτέ αυτόματα το νέο batch σε `active_batch_id`. Επιβεβαιώθηκε στο πρώτο πραγματικό end-to-end run (2026-08-06, βλ. Consequences): το `ingest_task` έγραψε ένα νέο, valid, immutable bronze batch (`3751e027-...`, 0 violations, `row_count` ταυτόσημο με το προηγούμενο), αλλά `warehouse/models/staging/stg_lapd_incidents.sql`'s `where batch_id = '{{ var("active_batch_id") }}'` διαβάζει το `active_batch_id` από `conf/warehouse.yml:12` — μια στατική, χειροκίνητη τιμή, ρητά τεκμηριωμένη εκεί ως "changing it is a deliberate, versioned commit" (Φάση 2). Το `dbt_build_task` που ακολούθησε στο ίδιο flow run έχτισε επομένως πάνω στο προηγούμενο batch, όχι στο φρεσκοτραβηγμένο. Αυτό είναι το σκόπιμο σχέδιο, όχι bug: μια αυτόματη batch-promotion θα προωθούσε ένα νέο ingest pull στο ενεργό warehouse χωρίς ανθρώπινο review — ακριβώς το είδος αυτοματισμού που το Φάση 2 σχόλιο ρητά αποτρέπει. Δεν ξαναδουλεύτηκε/άλλαξε εδώ, μόνο τεκμηριώνεται ρητά (βλ. Consequences) — δεν υπήρχε πριν αυτό το run κανένα σημείο τεκμηρίωσης που να συνδέει `flows/pipeline.py`'s `ingest_task`→`dbt_build_task` σειρά με αυτό το manual gate.

## Alternatives considered

| Εναλλακτική | Γιατί απορρίφθηκε |
|---|---|
| Δύο ξεχωριστά Prefect deployments (συχνό ingest/dbt/features + ξεχωριστό weekly retrain) | Acceptance είναι ενικός· recurring ingest schedule πάνω σε παγωμένο dataset είναι νεκρός κώδικας (κανόνας 9) |
| MLflow registry setup μεταφέρεται στη Φάση 7 μαζί με το serving path | Θα άφηνε το ήδη υπάρχον docstring (`fit_final`, "the one MLflow logs...") ψευδές μέχρι τότε· θα έσπαγε το ήδη καθιερωμένο boundary orchestration(6)/serving(7) |
| `mlflow` (πλήρες) + relax του `pandas==3.0.5` pin σε `<3` | Θα έσπαγε τεκμηριωμένη, δοκιμασμένη Phase 1 συμπεριφορά (`tests/test_bronze.py`'s all-string-invariant test) για χάρη ενός Phase 6 dependency |
| `file://` MLflow store + `MLFLOW_ALLOW_FILE_STORE=true` | Κρατάει το γράμμα θυσιάζοντας το ουσιαστικό· deprecated escape hatch, ρίσκο σε μελλοντικό mlflow upgrade |
| `skops` (default) με hand-maintained `skops_trusted_types` list | Θα έπρεπε να ακολουθεί τις εσωτερικές αλλαγές LightGBM API· `cloudpickle` αρκεί αφού το module ποτέ δεν φορτώνει artifact τρίτου μέρους |

## Consequences

Η Φάση 7 μπορεί να βρει πραγματικό registered model (`lgbm_poisson_<category>`) στο MLflow registry, φορτώσιμο με `mlflow.sklearn.load_model`/`mlflow.pyfunc.load_model`. Κανένα `mlflow ui` web dashboard δεν είναι διαθέσιμο τοπικά (mlflow-skinny) — επιθεώρηση runs/models μόνο προγραμματιστικά (`MlflowClient`, `mlflow.search_runs`). Αν χρειαστεί ποτέ το web UI, χρειάζεται νέο ADR που να επανεξετάζει το mlflow-skinny/pandas pin trade-off. Κάθε production fit αφήνει ένα MLflow run χωρίς φρέσκια held-out αξιολόγηση δικού του — γνωστός, καταγεγραμμένος περιορισμός, όχι bug.

`ingest_task` σε αυτό το flow δεν εγγυάται "φρέσκια" ενσωμάτωση στο ίδιο run. Κάθε flow run παράγει πάντα ένα νέο bronze batch (append-only, ADR-003), αλλά `dbt_build_task`/`features_task`/`retrain_and_publish_task` που ακολουθούν στο ίδιο run συνεχίζουν να διαβάζουν το `conf/warehouse.yml`'s pinned `active_batch_id` — όσες φορές κι αν τρέξει το flow on-demand, κάθε retrain θα ξαναχτίζει πάνω στο ίδιο ενεργό batch μέχρι κάποιος αλλάξει χειροκίνητα (και committed) το `active_batch_id`. Επιβεβαιώθηκε εμπειρικά (2026-08-06 πραγματικό run, acceptance evidence): νέο batch `3751e027-...` γράφτηκε στο bronze, `conf/warehouse.yml` παρέμεινε αναλλοίωτο, το `dbt build`/`features`/retrain του ίδιου run επικύρωσαν/χρησιμοποίησαν το προηγούμενο batch (`92ee3191-...`), όχι το νέο. Αν ποτέ χρειαστεί να «κλείσει» αυτό το χάσμα (auto-promotion μετά από review, ή ξεχωριστό explicit promotion step στο flow), χρειάζεται νέο ADR — δεν είναι αυτό το ίδιο σχέδιο.

Επανεξέταση αν: (α) το dataset παύσει να είναι παγωμένο (νέο ADR-003 revision trigger) — τότε το recurring-schedule σχέδιο εδώ χρειάζεται επανεξέταση· (β) χρειαστεί ποτέ το mlflow web UI — τότε το mlflow-skinny/pandas-pin trade-off χρειάζεται επανεξέταση· (γ) χρειαστεί ποτέ αυτόματη batch-promotion μέσα στο flow — τότε το manual-gate σχέδιο παραπάνω χρειάζεται νέο ADR, όχι σιωπηλή αλλαγή.

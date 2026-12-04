# ADR-010: Streamlit serving path — model version selection, SHAP dependency, "live" date scope

- **Ημερομηνία:** 2026-08-06
- **Κατάσταση:** Accepted
- **Φάση:** 7

## Context

Το `docs/01-plan.md`'s Φάση 7 (Streamlit app) απαιτεί: (α) η εφαρμογή να τρέχει από το registered MLflow model, όχι από ξαναφτιαγμένο fit· (β) το serving path να καλεί το ίδιο as-of feature-computation module με το training pipeline (ADR-003 §A4 μέρος 2). Τρία σημεία χρειάστηκαν ρητή απόφαση πριν τον κώδικα, τα δύο πρώτα σηκώθηκαν στο plan-then-code review:

1. Κανένα MLflow model version δεν έχει ποτέ λάβει stage/alias. `src/models/train/publish.py`'s `log_and_register()` καλεί `mlflow.sklearn.log_model(..., registered_model_name=...)` χωρίς ποτέ `transition_model_version_stage`/`set_registered_model_alias`. Το serving path χρειάζεται δικό του μηχανισμό επιλογής "τρέχον" μοντέλο.
2. SHAP δεν είναι κλειστή stack λίστα, αλλά το `01-plan.md`'s Phase 7 acceptance το ονομάζει ρητά ("πρόβλεψη, SHAP για το επιλεγμένο κελί").
3. `build_predict_matrix` κάνει πάντα inner join στο `panel_cell_day` (μέσω του κοινού `_select_rows`) — άρα το serving path δεν μπορεί ποτέ να προβλέψει για ημερομηνία χωρίς ήδη-γνωστό target. Το risk-map "live hit-rate" θα μπορούσε να παρεξηγηθεί ως πραγματικός χρόνος.

## Decision

Model version selection: `MlflowClient.search_model_versions(f"name='{registered_name}'")`, max επί `int(mv.version)`. Το `registered_name` παράγεται πάντα προγραμματιστικά από το κλειστό `CATEGORIES` σύνολο (`src.models.evaluate.backtest.CATEGORIES`), ποτέ raw user input — καμία ανάγκη escaping στο filter string. `int(...)` ρητά, όχι lexicographic `max()` πάνω σε strings (`ModelVersion.version` είναι string — χωρίς το cast, "9" > "10" λεξικογραφικά, ένα σιωπηλό λάθος-μοντέλο bug μόλις μια κατηγορία περάσει 9 registered versions). Υλοποίηση: `src/serving/registry.py`.

SHAP προστίθεται στο stack (νέο dependency group `app` στο `pyproject.toml`, μαζί με `streamlit`) — προτάθηκε στο reviewer κατά το plan-then-code round πριν εγκατασταθεί, εγκρίθηκε. `shap.TreeExplainer` δουλεύει απευθείας πάνω στο sklearn wrapper (`lgb.LGBMRegressor`) που επιστρέφει το `fit_final()` — καμία μετατροπή σε native `Booster` δεν χρειάζεται.

"Live" σημαίνει ιστορική ημερομηνία εντός του usable εύρους, όχι πραγματικός χρόνος. Ο date picker στο risk-map query-άρει `MAX(panel_cell_day.date)` απευθείας (όχι δεύτερο hardcoded `2023-12-31` literal) — το ίδιο το UI όριο προκύπτει από τα δεδομένα, όχι μόνο κείμενο. "Live hit-rate" σημαίνει "υπολογισμένο on-the-fly για την επιλεγμένη ιστορική ημέρα", όχι πρόβλεψη για μη-συμβάν ημερομηνία.

Το bit-for-bit test (Phase 7 acceptance #2) συγκρίνει training vs serving, όχι serving vs τον εαυτό του. `tests/test_serving_predict.py` παίρνει μία γραμμή από `dataset.build_train_matrix` και μία από `dataset.build_predict_matrix` (αυτό που καλεί το `src/serving/predict.py`) για το ίδιο `(h3_cell, date)`, ελέγχει πρώτα ισότητα column-set και μετά `pd.DataFrame.equals()` πάνω στις feature στήλες — έναντι ενός κοινού reference query (`dataset._select_rows`), ώστε ένα μελλοντικό ασύμμετρο refactor σε μία μόνο από τις δύο public συναρτήσεις να σπάσει ρητά το test.

## Alternatives considered

| Εναλλακτική | Γιατί απορρίφθηκε |
|---|---|
| MLflow stage (`Production`) ή alias (`champion`) στο registry | Θα απαιτούσε αλλαγή στο ήδη committed `publish.py` (Φάση 6, κλειστή) για ένα label που κανένα acceptance criterion δεν ζητά· max-version είναι επαρκές όσο υπάρχει ένα registration flow (retrain_and_publish_task). |
| Click-to-select κελί πάνω στο pydeck χάρτη (cell drill-down) | Θα χρειαζόταν επιπλέον streamlit-component εξάρτηση εκτός του ήδη κλειστού stack· `st.selectbox` ταξινομημένο κατά predicted risk καλύπτει το ίδιο use case χωρίς νέο dependency. |
| Test σύγκρισης `predict_for_date` έναντι δεύτερης κλήσης του ίδιου `predict_for_date` | Αυτο-επιβεβαιωτικό — θα περνούσε πάντα, ανεξάρτητα από πραγματικό training/serving drift (review finding, πριν τον κώδικα). |

## Consequences

Ευκολότερο: το serving path δεν χρειάζεται να ξέρει τίποτα για stages/aliases· ένα registration flow (`retrain_and_publish_task`) αρκεί.

Δυσκολότερο: αν ποτέ χρειαστεί rollback σε παλαιότερο version χωρίς νέο `fit_final`, η τρέχουσα λογική δεν το υποστηρίζει — θα χρειαστεί alias/stage τότε.

Επανεξέταση αν: ένα δεύτερο registration flow (π.χ. A/B ή shadow deployment) εμφανιστεί — τότε max-version δεν αρκεί πια να σημαίνει "το σωστό μοντέλο" και χρειάζεται ρητό stage/alias.

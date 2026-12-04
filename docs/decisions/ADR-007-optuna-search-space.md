# ADR-007: Optuna hyperparameter search space (LightGBM-Poisson)

- **Ημερομηνία:** 2026-08-04
- **Κατάσταση:** Accepted
- **Φάση:** 5

## Context

`docs/01-plan.md` Φάση 5 απαιτεί ρητά ένα ADR πριν τρέξει οποιοδήποτε Optuna search — όχι αναδρομικά αφού βγουν αποτελέσματα. Το NB GLM δεν έχει hyperparameter search (`statsmodels`' MLE εκτιμά το `alpha` απευθείας κατά το fit), οπότε αυτό το ADR αφορά αποκλειστικά το LightGBM-Poisson.

`docs/00-problem-statement.md` §7 λέει: tuning με TimeSeriesSplit μέσα στο train window, ποτέ random search πάνω σε shuffled folds. Το train window (ADR-006-adjusted) είναι 2020-12-30 → 2022-12-31.

## Decision

### Αντικειμενική συνάρτηση (objective)

Mean Poisson deviance (`src/models/evaluate/metrics.py`'s `mean_poisson_deviance`, ήδη υπάρχουσα από τη Φάση 4 — δεν ξαναγράφεται), μέσος όρος πάνω σε inner expanding-window folds εντός του train window — ίδιος μηχανισμός με το `generate_folds`/`Fold` του `evaluate/backtest.py` (Φάση 4), γενικευμένος ώστε να δέχεται αυθαίρετο `(start, end)` αντί για το hardcoded `backtest_year`, όχι νέος παράλληλος μηχανισμός. Inner folds: expanding window, μηνιαία, πάνω στους 24 μήνες 2021-01 → 2022-12 (12+ folds — το πρώτο inner fold χρειάζεται ήδη τουλάχιστον ένα έτος ιστορίας για τα lag/rolling features του train row να είναι νόημα, ίδιο σκεπτικό με το ADR-006 cold-start floor).

`sklearn.model_selection.TimeSeriesSplit` δεν χρησιμοποιείται απευθείας — δουλεύει πάνω σε αδιαφοροποίητο row index, όχι σε ημερολογιακές ημερομηνίες με fold-boundary σημασιολογία (ADR-003 §A1's as-of πειθαρχία), άρα θα χρειαζόταν wrapper γύρω από τον ίδιο μηχανισμό ούτως ή άλλως. Προτιμήθηκε η επέκταση του ήδη υπάρχοντος, ελεγμένου `generate_folds` (κανόνας 9, YAGNI — ένας μηχανισμός folds σε όλο το project, όχι δύο).

### Sampler

Optuna's default TPE sampler, seed διαβασμένο από `conf/base.yml`'s `random_seed` (τρέχουσα τιμή 42), όχι hardcoded literal μέσα στο module: `optuna.samplers.TPESampler(seed=load_config("base")["random_seed"])` περνιέται ρητά στο `create_study`. Δεν αφήνεται στο Optuna default seeding (μη-deterministic ανά process, κανόνας 7), και δεν διπλασιάζεται ως δικό του, αποσυνδεδεμένο literal — αν το `random_seed` αλλάξει στο config (π.χ. για διαφορετικό reproducibility πείραμα), το Optuna search πρέπει να το ακολουθήσει αυτόματα, όχι να μείνει σιωπηλά στο παλιό seed.

### Search space

| Παράμετρος | Εύρος | Αιτιολόγηση |
|---|---|---|
| `num_leaves` | int, [15, 255], log | Κύριος μοχλός πολυπλοκότητας δέντρου· 255 = LightGBM default άνω όριο πριν γίνει ασταθές σε ~1M γραμμές/220 features. |
| `max_depth` | int, [3, 12] | Έλεγχος overfitting ανεξάρτητος από `num_leaves` (LightGBM leaf-wise growth μπορεί να παράξει βαθιά, ασύμμετρα δέντρα χωρίς ρητό cap). |
| `learning_rate` | float, [0.01, 0.3], log | Τυπικό LightGBM εύρος· log-scale γιατί η επίδραση είναι πολλαπλασιαστική, όχι γραμμική. |
| `n_estimators` | int, [100, 2000], με early stopping (`50` rounds, στο validation fold) | Άνω όριο υπολογιστικού κόστους ανά trial· early stopping αποτρέπει σπατάλη σε ήδη-συγκλίνοντα trees. |
| `min_child_samples` | int, [10, 200], log | Στο πυκνό πλέγμα (2.5M γραμμές, 77.6% zero-inflation, HANDOFF Φάση 2) χρειάζεται κάτω όριο πάνω από το LightGBM default (20) για να μην ταιριάζει θόρυβο σε σπάνια μη-μηδενικά κελιά. |
| `subsample` (+`subsample_freq=1`) | float, [0.5, 1.0] | Bagging κατά γραμμή — μειώνει variance σε δεδομένα με ισχυρή χωρική αυτοσυσχέτιση (near-repeat, §4). |
| `colsample_bytree` | float, [0.5, 1.0] | Bagging κατά feature — 220 στήλες, πολλές συσχετισμένες (lag_1..lag_364 ίδιου κελιού), μειώνει redundant splits. |
| `reg_alpha` | float, [1e-8, 10.0], log | L1, τυπικό εύρος. |
| `reg_lambda` | float, [1e-8, 10.0], log | L2, τυπικό εύρος. |

`objective="poisson"` είναι σταθερό, όχι μέρος του search space (§7: LightGBM-Poisson είναι το primary μοντέλο· tweedie ρητά εκτός scope εδώ, βλ. πλάνο Φάσης 5 §5).

### Αριθμός trials — μέθοδος, όχι μαντεμένος αριθμός

Ίδιο pattern με το `conf/baselines.yml`'s KDE bandwidth (Φάση 4, round 18 blocking #3: "κρατά μόνο τη μέθοδο, όχι τιμή") — ο αριθμός trials δεν καρφώνεται a priori χωρίς μέτρηση. Η μέθοδος (αναθεωρημένη μετά την πρώτη πραγματική calibration, βλ. παρακάτω):

1. Πριν το πραγματικό search, ένα calibration βήμα (`lgbm_poisson.calibrate_single_fit_seconds`) μετράει το wall-clock ενός ενός LightGBM fit πάνω στο πλήρες train window (χωρίς CV, fixed μεσαίες τιμές υπερπαραμέτρων) στο πραγματικό `data/warehouse.duckdb`. Μετρημένο (2026-08-04, τοπικό dev machine, CPU, category=total): `single_fit_seconds ≈ 54-59s`.
2. `cost_per_trial_seconds ≈ n_inner_folds × single_fit_seconds` (κάθε trial επαναλαμβάνει το fit σε κάθε inner fold — πραγματικά ελαφρώς υποεκτίμηση, αφού το calibration fit δεν κάνει early stopping ενώ το πραγματικό `objective()` ναι).
3. `n_trials` είναι σταθερό στο πάτωμα, 30 — όχι πλέον υπολογισμένο από `floor(target_budget_seconds / cost_per_trial_seconds)` όπως αρχικά σχεδιάστηκε (βλ. αναθεώρηση παρακάτω). Το πάτωμα 30 δεν χαλαρώνει ποτέ: κάτω από αυτό, ένα TPE search σε 8-διάστατο χώρο είναι ουσιαστικά τυχαία δειγματοληψία, όχι sample-efficient search — θα υπονόμευε τον ίδιο τον σκοπό του Optuna, όχι απλά "λιγότερο αποτελεσματικό". Το `target_budget_seconds` (§"Αναθεώρηση" παρακάτω) είναι πλέον συνέπεια αυτής της απόφασης, όχι είσοδος σε αυτήν.
4. Οροφή 80: πάνω από αυτό το marginal όφελος ανά επιπλέον trial σε ~8-διάστατο χώρο είναι μικρό ενώ το κόστος γραμμικό — παραμένει ως ήταν, δεν άγγιξε η αναθεώρηση.

Η τελική τιμή (`n_trials=30`, μετρημένα `single_fit_seconds`/`cost_per_trial_seconds`) είναι ήδη καταγεγραμμένη στο `conf/models.yml`.

### Αναθεώρηση μετά το πρώτο πραγματικό calibration run

Το αρχικό σχέδιο (§"Αριθμός trials" βημάτων 1-4 όπως γράφτηκαν πριν από οποιαδήποτε πραγματική μέτρηση) υπέθεσε `target_budget_seconds = 5400` (90 λεπτά) ως λογικό όριο για ολόκληρο το search, με `n_inner_folds = 24` (πλήρες 2021-01→2022-12 inner-CV εύρος, ίδιος αριθμός με τα Φάσης-4 backtest folds). Το πρώτο πραγματικό calibration run πάνω στο `data/warehouse.duckdb` έδειξε ότι αυτή η υπόθεση ήταν λάθος-μεγέθους, όχι απλά ανακριβής: μετρημένο `single_fit_seconds ≈ 58.9s` (πλήρες train window, χωρίς CV), και με `n_inner_folds = 24`, `cost_per_trial_seconds ≈ 1413.6s` (~23.6 λεπτά/trial). Το πάτωμα `n_trials=30` θα κόστιζε ~11.8 ώρες τοπικά — μία τάξη μεγέθους πάνω από την αρχική υπόθεση των 90 λεπτών.

Δύο επιλογές εξετάστηκαν για να επανέλθει το κόστος σε λογικό εύρος, και μία απορρίφθηκε ρητά:

- **Απορρίφθηκε: χαλάρωση του πατώματος `n_trials` κάτω από 30.** Με `n_trials_raw ≈ 3.82` (24 folds), ένα search 3-4 trials σε 8-διάστατο χώρο δεν είναι "λιγότερο αποτελεσματικό" TPE search — είναι ουσιαστικά τυχαία δειγματοληψία, χωρίς αρκετά δείγματα να χτιστεί χρήσιμο surrogate model. Θα ακύρωνε τον λόγο ύπαρξης του Optuna σε αυτή τη φάση, όχι απλά θα υποβάθμιζε την ποιότητά του.
- **Απορρίφθηκε (σιωπηρά, δεν επιλέχθηκε): μείωση του training budget (`_N_ESTIMATORS_MAX`/`_EARLY_STOPPING_ROUNDS`) μόνο μέσα στο `objective()` για να φθηνύνει το search.** Κρυφός κίνδυνος: αν το search-time budget είναι μικρότερο από το budget που θα χρησιμοποιήσει το `fit_final()` στο τέλος, τα επιλεγμένα υπερπαράμετρα (π.χ. υψηλότερο `learning_rate` που αντισταθμίζει λιγότερα boosting rounds) θα ήταν tuned για διαφορετικό training regime από αυτό που πραγματικά θα τρέξει — υποβέλτιστο fit_final, όχι απλώς φθηνότερο search.
- **Επιλέχθηκε: μείωση του `n_inner_folds` από 24 σε 8**, ειδικά για το Optuna inner-CV (`lgbm_poisson._INNER_CV_MONTH_RANGE`), όχι για το Φάσης 4/5 backtest (που κρατά τα 12 folds του ανεπηρέαστα). Τα πιο πρόσφατα 8 μήνες του train window (2022-05→2022-12), όχι τα πρώτα 8: χρονολογικά πλησιέστερα στο καθεστώς που το μοντέλο πραγματικά καλείται να προβλέψει (2023 backtest/serving), και hyperparameter ranking μεταξύ trials δεν χρειάζεται τον ίδιο αριθμό folds με την τελική αξιολόγηση για να δώσει χρήσιμο σήμα — 8 folds είναι αρκετά σημεία ώστε ο θόρυβος ανά fold να μην κυριαρχεί στη μέση τιμή, χωρίς να πολλαπλασιάζει το κόστος 3x πάνω από το απολύτως αναγκαίο.

Με `n_inner_folds = 8`: μετρημένο `cost_per_trial_seconds ≈ 435.1s` (~7.25 λεπτά/trial), `n_trials=30` → ~3.63 ώρες lower bound (χωρίς early-stopping overhead — στην πράξη κάπως περισσότερο). Αποδεκτό ως background/overnight job, όχι μέρος CI, δεν τρέχει σε κάθε commit — τρέχει σπάνια, μόνο όταν το search space (ADR-007 §"Search space") αλλάξει ουσιαστικά. Το `target_budget_seconds` στο `conf/models.yml` ενημερώθηκε από το αρχικό λάθος-μεγέθους `5400` σε ρεαλιστικό εύρος (§"Environment" section, ίδιο αρχείο) — καταγράφεται ως το πραγματικό μετρημένο κόστος, όχι ως αρχικός στόχος που πλέον δεσμεύει το `n_inner_folds`/`n_trials`.

### Environment του calibration/search run

Τοπικό dev machine, CPU (ρητή απόφαση χρήστη, όχι Kaggle GPU). Το `data/warehouse.duckdb` είναι ήδη τοπικό αρχείο (κανένα upload/dataset sync σε εξωτερικό notebook service), και LightGBM CPU σε ~1M γραμμές × 220 στήλες (το μέγεθος του ADR-006-adjusted train window) είναι συνήθως αρκετά γρήγορο ώστε να μη χρειάζεται GPU — καμία εξάρτηση σε notebook runtime, credentials, ή data-transfer βήμα εκτός αυτού του repo.

Συνέπεια στο §"Αριθμός trials": το `target_budget_seconds = 5400` και το μετρημένο `single_fit_seconds` αναφέρονται ρητά σε CPU wall-clock σε αυτό το μηχάνημα — αν ποτέ αλλάξει το compute backend (π.χ. GPU τοπικά, ή cloud notebook), το calibration ξανατρέχει σε εκείνο το backend πριν αλλάξει ο αριθμός· δεν μεταφέρεται σιωπηρά ένα CPU-μετρημένο `n_trials` σε διαφορετικό υλικό. Ο τελικός `n_trials` που καταλήγει στο `conf/models.yml` είναι fixed, ίδιος αριθμός παντού ανεξαρτήτως ποιο μηχάνημα εκτελεί μετά το search (κανόνας 7 — το config value είναι η μία πηγή αλήθειας, όχι κάτι που ξαναϋπολογίζεται ανά run).

Δεν υπάρχει Kaggle/notebook runner σε αυτή τη φάση — αν χρειαστεί μελλοντικά (π.χ. πολύ μεγαλύτερο search space που δεν χωράει στο dev machine budget), θα είναι ρητά thin: import απευθείας από `src/models/train/` (`lgbm_poisson.run_search`/`fit_final`), όχι δεύτερη, παράλληλη υλοποίηση του search μέσα σε notebook cells — ίδιο "ένα mechanism" πνεύμα με κάθε άλλο μέρος αυτού του project. Δεν γράφεται τώρα, μόνο η αρχή καταγράφεται εδώ ώστε να μην αυτοσχεδιαστεί αν χρειαστεί αργότερα.

### Pruning

`optuna.pruners.NopPruner` — κανένα pruning. Το `n_trials` είναι ήδη μικρό (πάτωμα/οροφή `[30, 80]`, §"Αριθμός trials" παραπάνω) — το `MedianPruner` χρειάζεται αρκετά ολοκληρωμένα trials πριν η διάμεσός του γίνει αξιόπιστο σημείο σύγκρισης για early-abandon αποφάσεις· σε αυτή την κλίμακα το πραγματικό όφελος (λιγότερος υπολογιστικός χρόνος) δεν δικαιολογεί την επιπλέον πολυπλοκότητα (κανόνας 9, YAGNI) — ιδίως αφού κάθε trial ήδη έχει δικό του early stopping στο `n_estimators` (§"Search space" παραπάνω), που καλύπτει το πιο συνηθισμένο σπάταλο σενάριο (πολλά boosting rounds χωρίς βελτίωση) χωρίς να χρειάζεται pruning στο επίπεδο cross-trial.

## Alternatives considered

| Εναλλακτική | Γιατί απορρίφθηκε |
|---|---|
| `sklearn.model_selection.TimeSeriesSplit` απευθείας πάνω στο DataFrame | Δουλεύει σε row index, όχι ημερολογιακές ημερομηνίες — θα χρειαζόταν wrapper γύρω από το ίδιο πρόβλημα που το `generate_folds` λύνει ήδη· δύο μηχανισμοί folds στο ίδιο project (κανόνας 9). |
| Grid search | Εκθετικό κόστος σε 9 διαστάσεις· TPE είναι sample-efficient χωρίς να χρειάζεται προκαθορισμένο πλέγμα τιμών. |
| Fixed `n_trials` (π.χ. "50", χωρίς μέτρηση) | Ακριβώς το λάθος που αναγνωρίστηκε στο review — αυθαίρετος αριθμός χωρίς ποσοτική αγκύρωση στο πραγματικό κόστος training σε αυτό το dataset. |
| Random search αντί για TPE | Optuna's TPE κυριαρχεί έναντι random σε ενημερωμένα benchmarks για ≤10-διάστατους χώρους με μέτριο αριθμό trials· καμία λόγος να προτιμηθεί το απλούστερο. |

## Consequences

Ευκολότερο: το search space είναι πλήρως αναπαραγώγιμο (seed + καταγεγραμμένα εύρη) και ελεγμένο πριν τρέξει, όχι tuned εκ των υστέρων για να "βγει" καλύτερο νούμερο. Ο μηχανισμός folds είναι ο ίδιος παντού στο project (evaluate/backtest.py's `generate_folds`, γενικευμένο).

Δυσκολότερο: ο πραγματικός `n_trials` δεν είναι γνωστός μέχρι να τρέξει το calibration βήμα σε πραγματικά δεδομένα — δεν μπορεί να προγραμματιστεί το ακριβές wall-clock κόστος του search εκ των προτέρων, μόνο το εύρος `[30, 80]` trials.

Επανεξέταση αν: το feature set αλλάξει ουσιαστικά (πχ πολύ περισσότερες στήλες θα αύξανε το `single_fit_seconds` πέρα από την τρέχουσα εκτίμηση, αλλάζοντας τον υπολογισμένο `n_trials`) ή αν το NB GLM (Φάση 5, χωρίς δικό του search σήμερα) αποδειχθεί να χρειάζεται δικό του tuned dispersion mechanism πέρα από το plain MLE `alpha`.

**Search scope, μία απόφαση ακόμα (2026-08-04, πριν γραφτεί το `model_backtest.py`):** το Optuna search τρέχει μόνο για `category=total` (y_total, το primary target, §7) — όχι ξεχωριστό search ανά κατηγορία (violent/property/vehicle). Τα ίδια tuned hyperparameters και το ίδιο `n_estimators` (`lgbm_poisson.select_final_n_estimators`, από το `total`-tuned study) επαναχρησιμοποιούνται στο `fit_final` για κάθε κατηγορία στο `model_backtest.py`'s backtest — μόνο το training data (`y`) διαφέρει ανά κατηγορία, όχι τα hyperparameters. Ο λόγος: ξεχωριστό search ανά κατηγορία θα κόστιζε ~4×3.6 ώρες ≈ 14.4 ώρες συνολικά αντί για ~3.6, χωρίς εγγυημένο ανάλογο όφελος — το §9 κριτήριο επιτυχίας αφορά ρητά το `y_total`/B3, όχι per-category tuning.

Επανεξέταση αν: το `model_backtest.py`'s §9 comparison δείξει μια κατηγορία να αποδίδει σαφώς χειρότερα από το δικό της B3 baseline — ένδειξη ότι τα `total`-tuned hyperparameters δεν γενικεύουν σε εκείνη την κατηγορία, οπότε αξίζει δικό της search.

**Determinism, διευκρίνιση (2026-08-06, real-rerun εύρημα κατά την υλοποίηση του fairness audit, ADR-008):** ("seeds παντού") ισχύει fit-level, όχι πλήρως search-level, και αυτό το ADR το κράταγε σιωπηρά ασαφές. Δύο ανεξάρτητα πλήρη reruns του `model_backtest.main()` (`data/warehouse.duckdb`, ίδιο `random_seed`, ίδιο search space) συγκρίθηκαν ρητά:

- **Fit-level: πλήρως deterministic, επιβεβαιωμένο δύο φορές ανεξάρτητα.** Δοσμένων ίδιων `best_params`/`n_estimators` (φορτωμένα από το ήδη γραμμένο `reports/models/lgbm_tuned_params.json`, όχι ξανα-search), 12 φρέσκα `fit_final` fits (`fairness_predictions.py`, δικές τους subprocesses) ταίριαξαν με το ίδιο rerun's `backtest_metrics.json` μέχρι float64 epsilon (max relative diff `1.6e-16` σε mean Poisson deviance) — το NB GLM ήταν ήδη γνωστό ως fit-level deterministic (`max_alpha_diff=0.0`, δύο ανεξάρτητες φορές νωρίτερα σε αυτή τη φάση).
- **Search-level: όχι πλήρως deterministic.** Δύο ανεξάρτητα `run_search()` calls (ίδιο seeded `TPESampler`) δεν κατέληξαν στα ίδια `best_params` — το LightGBM/total backtest του δεύτερου rerun διέφερε από το πρώτο (committed) κατά ~0.02%-0.07% relative σε mean Poisson deviance/PAI@5, ανά fold· το NB GLM (χωρίς search) παρέμεινε αμετάβλητο. Υπόθεση, όχι επιβεβαιωμένη περαιτέρω και εκτός scope εδώ: LightGBM's multi-threaded histogram building δεν είναι bit-exact χωρίς `deterministic=True` — η early-stopping απόφαση μέσα σε κάθε trial του search (`objective()`'s inner-CV fits, που έχουν early stopping, σε αντίθεση με το τελικό `fit_final` που δεν έχει) θα μπορούσε να διαφέρει ελάχιστα ανά run, και μέσα σε 30 διαδοχικά trials όπου το TPE χτίζει το surrogate model του πάνω στα προηγούμενα αποτελέσματα, μια μικροδιαφορά νωρίς θα μπορούσε να «διακλαδώσει» σε διαφορετικό τελικό `best_params`.

Συνέπεια για το §9: τα ήδη committed συμπεράσματα του §9 δεν επηρεάζονται — προέρχονται από ένα μόνο, εσωτερικά συνεπές run (ίδιο search → ίδιο backtest, ίδια αναφορά), δεν χρειάζεται να είναι bit-identical με ένα μελλοντικό rerun για να παραμένουν έγκυρα. Σημαίνει όμως ρητά ότι ένα μελλοντικό πλήρες rerun (π.χ. debugging, re-analysis) θα παράξει ελαφρώς διαφορετικά LightGBM νούμερα (~0.1% τάξη μεγέθους) — αναμενόμενο, όχι bug, εφόσον η διαφορά μένει σε αυτή την τάξη μεγέθους.

Επανεξέταση αν: χρειαστεί ποτέ πλήρες search-level determinism (π.χ. ένα μελλοντικό debugging session όπου η ~0.1% διαφορά μπερδεύει μια σύγκριση) — προαιρετικό fix: `deterministic=True` + `num_threads=1` στο LightGBM (`_FIXED_PARAMS`), με γνωστό κόστος ταχύτητας· δεν αλλάζει αναδρομικά κανένα ήδη committed αποτέλεσμα.

# ADR-002: Ταξινόμηση crime codes σε violent / property / vehicle / EXCLUDED

- **Ημερομηνία:** 2026-07-23
- **Κατάσταση:** Accepted
- **Φάση:** 0 (προαπαιτούμενο για Φάση 2, `int_crime_taxonomy`)

## Context

Το `docs/00-problem-statement.md` §3 ορίζει το scope: μοντελοποιούμε αποκλειστικά victim-generated αδικήματα (λογική Part I offenses του UCR). Αδικήματα που εντοπίζονται μέσω προληπτικής/διακριτικής αστυνόμευσης (discretionary / proactive policing) — ναρκωτικά, οπλοκατοχή, πορνεία, τροχαίες, διατάραξη — αποκλείονται, γιατί η συχνότητά τους μετράει πού περιπολεί η αστυνομία και όχι πού συμβαίνει έγκλημα. Η συμπερίληψή τους θα δημιουργούσε feedback loop (predictive policing critique).

Χρειάζεται μια ρητή, ελεγχόμενη αντιστοίχιση των 140 πρωτότυπων `crime_code` τιμών (από `reference/dictionaries/crime_codes.json`) στις 3 target κατηγορίες (`violent`, `property`, `vehicle`) ή σε `EXCLUDED`. Αυτό το ADR είναι η πηγή αλήθειας για το `int_crime_taxonomy` dbt model στη Φάση 2.

Η πρώτη εκδοχή αυτού του ADR εφάρμοζε ένα μόνο κριτήριο αποκλεισμού (proactive vs victim-generated) και κατέληγε σε 94.04% in-scope — ύποπτα υψηλό ποσοστό για μια αρχή που υποτίθεται φιλτράρει σοβαρά. Ο λόγος: έλειπε ένα δεύτερο, εξίσου δεσμευτικό κριτήριο. Ένα αδίκημα μπορεί να είναι απόλυτα victim-generated (κάποιος καλεί για να αναφέρει βλάβη) και ταυτόχρονα να μην έχει νόημα ως χωρικό σήμα, αν η συντεταγμένη που καταγράφεται δεν αντιστοιχεί στο πού συνέβη το αδίκημα.

Τα τρία δεσμευτικά κριτήρια αποκλεισμού:

1. **Proactive / non-victim-generated.** Το αδίκημα εντοπίζεται τυπικά μέσω πρωτοβουλίας αστυνόμευσης (περιπολία, έλεγχος, σύλληψη, task-force έρευνα, compliance check) και όχι μέσω αναφοράς θύματος για ένα μεμονωμένο περιστατικό βλάβης. Η συχνότητά του μετράει πού επικεντρώνεται η αστυνόμευση, όχι πού συμβαίνει βλάβη — feedback loop.
2. **Spatial invalidity.** Το αδίκημα είναι victim-generated, αλλά η συντεταγμένη που καταγράφεται δηλώνει πού αναφέρθηκε/ανακαλύφθηκε το αδίκημα (τράπεζα, σπίτι του θύματος, αστυνομικό τμήμα) και όχι πού συνέβη — τυπικά επειδή η τέλεση είναι διάχυτη στον χρόνο, απομακρυσμένη (τηλέφωνο/ταχυδρομείο/διαδίκτυο) ή απλά άγνωστη. Τυπικά παραδείγματα: κλοπή ταυτότητας, fraud/bunco, forgery, embezzlement, cyber-enabled αδικήματα. Ένα κελί πλέγματος με πολλά τέτοια περιστατικά δεν σημαίνει ότι εκεί «συμβαίνει» κάτι — σημαίνει ότι εκεί αναφέρθηκαν.
3. **Residual — δεν ανήκει σε καμία target κατηγορία.** Το αδίκημα περνάει και τα δύο θετικά κριτήρια (victim-generated και spatially valid), αλλά δεν αντιστοιχεί στον ορισμό καμίας από τις 3 target κατηγορίες (violent/property/vehicle). Δύο υποπεριπτώσεις: (α) δεν υπάρχει ανθρώπινο θύμα ή περιουσία/όχημά του (π.χ. cruelty to animals), ή (β) υπάρχει ανθρώπινο θύμα αλλά η φύση της πράξης δεν είναι σωματική βία, κλοπή περιουσίας, ή κλοπή οχήματος — π.χ. παραβίαση δικαστικής/προστατευτικής εντολής (βλ. οριακή περίπτωση #12). Ένας κωδικός δεν μπορεί να μείνει EXCLUDED χωρίς να ενεργοποιεί ένα από τα [1]/[2]/[3] — δεν υπάρχει αποκλεισμός «χωρίς λόγο».

Κάθε EXCLUDED κωδικός παρακάτω επισημαίνεται με το κριτήριο που ενεργοποιεί (`[1]`, `[2]`, `[3]`, ή συνδυασμός [1]+[2] — «και τα δύο»). Το `[3]` δεν είναι «κατάλοιπο χωρίς λόγο» — είναι ισοδύναμο δεσμευτικό κριτήριο με τα [1]/[2], απλά ελέγχει το ταίριασμα με τον ορισμό κατηγορίας αντί για το victim-generated/spatial status.

Κριτήριο ένταξης (θετικό): ένα αδίκημα μπαίνει στο scope μόνο αν (α) η χρονική στιγμή καταγραφής του είναι ελεγχόμενη από θύμα/μάρτυρα που καλεί την αστυνομία, και (β) η καταγεγραμμένη συντεταγμένη αντιστοιχεί αξιόπιστα στο σημείο τέλεσης. Αυτό είναι το ίδιο κριτήριο κατά πνεύμα με τα Part I offenses του UCR, επεκτεταμένο με λογική συνέπεια σε συγγενείς κατηγορίες (π.χ. simple assault, sexual offenses) που δεν είναι τυπικά Part I αλλά είναι εξίσου victim-generated και spatially valid.

## Decision

Ταξινόμηση όλων των 140 codes σε 4 κλάσεις. Πίνακας πλήρης παρακάτω. Πηγή volumes: `reference/source/Crime-Data-LAPD.csv`, στήλη `Crm Cd`, 1.004.847 γραμμές (raw, πριν κανένα φιλτράρισμα/dedup).

### Πίνακας αντιστοίχισης

| Code | Περιγραφή | Κατηγορία |
|---|---|---|
| 110 | CRIMINAL HOMICIDE | violent |
| 113 | MANSLAUGHTER, NEGLIGENT | violent |
| 121 | RAPE, FORCIBLE | violent |
| 122 | RAPE, ATTEMPTED | violent |
| 210 | ROBBERY | violent |
| 220 | ATTEMPTED ROBBERY | violent |
| 230 | ASSAULT WITH DEADLY WEAPON, AGGRAVATED ASSAULT | violent |
| 231 | ASSAULT WITH DEADLY WEAPON ON POLICE OFFICER | violent |
| 235 | CHILD ABUSE (PHYSICAL) - AGGRAVATED ASSAULT | violent |
| 236 | INTIMATE PARTNER - AGGRAVATED ASSAULT | violent |
| 237 | CHILD NEGLECT | violent |
| 250 | SHOTS FIRED AT MOVING VEHICLE, TRAIN OR AIRCRAFT | violent |
| 251 | SHOTS FIRED AT INHABITED DWELLING | violent |
| 434 | FALSE IMPRISONMENT | violent |
| 622 | BATTERY ON A FIREFIGHTER | violent |
| 623 | BATTERY POLICE (SIMPLE) | violent |
| 624 | BATTERY - SIMPLE ASSAULT | violent |
| 625 | OTHER ASSAULT | violent |
| 626 | INTIMATE PARTNER - SIMPLE ASSAULT | violent |
| 627 | CHILD ABUSE (PHYSICAL) - SIMPLE ASSAULT | violent |
| 760 | LEWD/LASCIVIOUS ACTS WITH CHILD | violent |
| 761 | BRANDISH WEAPON | violent |
| 763 | STALKING | violent |
| 810 | SEX, UNLAWFUL (INC MUTUAL CONSENT, PENETRATION W/ FRGN OBJ) | violent |
| 812 | CRM AGNST CHLD (13 OR UNDER) (14-15 & SUSP 10 YRS OLDER) | violent |
| 813 | CHILD ANNOYING (17YRS & UNDER) | violent |
| 815 | SEXUAL PENETRATION W/FOREIGN OBJECT | violent |
| 820 | ORAL COPULATION | violent |
| 821 | SODOMY/SEXUAL CONTACT B/W PENIS OF ONE PERS TO ANUS OTH | violent |
| 830 | INCEST (SEXUAL ACTS BETWEEN BLOOD RELATIVES) | violent |
| 850 | INDECENT EXPOSURE | violent |
| 860 | BATTERY WITH SEXUAL CONTACT | violent |
| 870 | CHILD ABANDONMENT | violent |
| 910 | KIDNAPPING | violent |
| 920 | KIDNAPPING - GRAND ATTEMPT | violent |
| 922 | CHILD STEALING | violent |
| 928 | THREATENING PHONE CALLS/LETTERS | violent |
| 930 | CRIMINAL THREATS - NO WEAPON DISPLAYED | violent |
| 956 | LETTERS, LEWD - TELEPHONE CALLS, LEWD | violent |
| 310 | BURGLARY | property |
| 320 | BURGLARY, ATTEMPTED | property |
| 341 | THEFT-GRAND ($950.01 & OVER) EXCPT,GUNS,FOWL,LIVESTK,PROD | property |
| 343 | SHOPLIFTING-GRAND THEFT ($950.01 & OVER) | property |
| 345 | DISHONEST EMPLOYEE - GRAND THEFT | property |
| 349 | GRAND THEFT / AUTO REPAIR | property |
| 350 | THEFT, PERSON | property |
| 351 | PURSE SNATCHING | property |
| 352 | PICKPOCKET | property |
| 353 | DRUNK ROLL | property |
| 440 | THEFT PLAIN - PETTY ($950 & UNDER) | property |
| 441 | THEFT PLAIN - ATTEMPT | property |
| 442 | SHOPLIFTING - PETTY THEFT ($950 & UNDER) | property |
| 443 | SHOPLIFTING - ATTEMPT | property |
| 444 | DISHONEST EMPLOYEE - PETTY THEFT | property |
| 445 | DISHONEST EMPLOYEE ATTEMPTED THEFT | property |
| 446 | PETTY THEFT - AUTO REPAIR | property |
| 450 | THEFT FROM PERSON - ATTEMPT | property |
| 451 | PURSE SNATCHING - ATTEMPT | property |
| 452 | PICKPOCKET, ATTEMPT | property |
| 453 | DRUNK ROLL - ATTEMPT | property |
| 470 | TILL TAP - GRAND THEFT ($950.01 & OVER) | property |
| 471 | TILL TAP - PETTY ($950 & UNDER) | property |
| 473 | THEFT, COIN MACHINE - GRAND ($950.01 & OVER) | property |
| 474 | THEFT, COIN MACHINE - PETTY ($950 & UNDER) | property |
| 475 | THEFT, COIN MACHINE - ATTEMPT | property |
| 480 | BIKE - STOLEN | property |
| 485 | BIKE - ATTEMPTED STOLEN | property |
| 487 | BOAT - STOLEN | property |
| 648 | ARSON | property |
| 740 | VANDALISM - FELONY ($400 & OVER, ALL CHURCH VANDALISMS) | property |
| 745 | VANDALISM - MISDEAMEANOR ($399 OR UNDER) | property |
| 924 | TELEPHONE PROPERTY - DAMAGE | property |
| 950 | DEFRAUDING INNKEEPER/THEFT OF SERVICES, OVER $950.01 | property |
| 951 | DEFRAUDING INNKEEPER/THEFT OF SERVICES, $950 & UNDER | property |
| 330 | BURGLARY FROM VEHICLE | vehicle |
| 331 | THEFT FROM MOTOR VEHICLE - GRAND ($950.01 AND OVER) | vehicle |
| 410 | BURGLARY FROM VEHICLE, ATTEMPTED | vehicle |
| 420 | THEFT FROM MOTOR VEHICLE - PETTY ($950 & UNDER) | vehicle |
| 421 | THEFT FROM MOTOR VEHICLE - ATTEMPT | vehicle |
| 433 | DRIVING WITHOUT OWNER CONSENT (DWOC) | vehicle |
| 510 | VEHICLE - STOLEN | vehicle |
| 520 | VEHICLE - ATTEMPT STOLEN | vehicle |
| 522 | VEHICLE, STOLEN - OTHER (MOTORIZED SCOOTERS, BIKES, ETC) | vehicle |

| Code | Περιγραφή | Κατηγορία | Κριτήριο |
|---|---|---|---|
| 347 | GRAND THEFT / INSURANCE FRAUD | EXCLUDED | [2] |
| 354 | THEFT OF IDENTITY | EXCLUDED | [2] |
| 432 | BLOCKING DOOR INDUCTION CENTER | EXCLUDED | [1] |
| 435 | LYNCHING | EXCLUDED | [1] |
| 436 | LYNCHING - ATTEMPTED | EXCLUDED | [1] |
| 437 | RESISTING ARREST | EXCLUDED | [1] |
| 438 | RECKLESS DRIVING | EXCLUDED | [1] |
| 439 | FALSE POLICE REPORT | EXCLUDED | [1] |
| 647 | THROWING OBJECT AT MOVING VEHICLE | EXCLUDED | [1] |
| 649 | DOCUMENT FORGERY / STOLEN FELONY | EXCLUDED | [2] |
| 651 | DOCUMENT WORTHLESS ($200.01 & OVER) | EXCLUDED | [2] |
| 652 | DOCUMENT WORTHLESS ($200 & OVER) | EXCLUDED | [2] |
| 653 | CREDIT CARDS, FRAUD USE ($950.01 & OVER) | EXCLUDED | [2] |
| 654 | CREDIT CARDS, FRAUD USE ($950 & UNDER) | EXCLUDED | [2] |
| 660 | COUNTERFEIT | EXCLUDED | [2] |
| 661 | UNAUTHORIZED COMPUTER ACCESS | EXCLUDED | [2] |
| 662 | BUNCO, GRAND THEFT | EXCLUDED | [2] |
| 664 | BUNCO, PETTY THEFT | EXCLUDED | [2] |
| 666 | BUNCO, ATTEMPT | EXCLUDED | [2] |
| 668 | EMBEZZLEMENT, GRAND THEFT ($950.01 & OVER) | EXCLUDED | [2] |
| 670 | EMBEZZLEMENT, PETTY THEFT ($950 & UNDER) | EXCLUDED | [2] |
| 753 | DISCHARGE FIREARMS/SHOTS FIRED | EXCLUDED | [1] |
| 755 | BOMB SCARE | EXCLUDED | [1] |
| 756 | WEAPONS POSSESSION/BOMBING | EXCLUDED | [1] |
| 762 | LEWD CONDUCT | EXCLUDED | [1] |
| 805 | PIMPING | EXCLUDED | [1] |
| 806 | PANDERING | EXCLUDED | [1] |
| 814 | CHILD PORNOGRAPHY | EXCLUDED | [2] (και [1]) |
| 822 | HUMAN TRAFFICKING - COMMERCIAL SEX ACTS | EXCLUDED | [1] (και [2]) |
| 840 | BEASTIALITY, CRIME AGAINST NATURE SEXUAL ASSLT WITH ANIM | EXCLUDED | [3] |
| 845 | SEX OFFENDER REGISTRANT OUT OF COMPLIANCE | EXCLUDED | [1] |
| 865 | DRUGS, TO A MINOR | EXCLUDED | [1] |
| 880 | DISRUPT SCHOOL | EXCLUDED | [1] |
| 882 | INCITING A RIOT | EXCLUDED | [1] |
| 884 | FAILURE TO DISPERSE | EXCLUDED | [1] |
| 886 | DISTURBING THE PEACE | EXCLUDED | [1] |
| 888 | TRESPASSING | EXCLUDED | [1] |
| 890 | FAILURE TO YIELD | EXCLUDED | [1] |
| 900 | VIOLATION OF COURT ORDER | EXCLUDED | [3] |
| 901 | VIOLATION OF RESTRAINING ORDER | EXCLUDED | [3] |
| 902 | VIOLATION OF TEMPORARY RESTRAINING ORDER | EXCLUDED | [3] |
| 903 | CONTEMPT OF COURT | EXCLUDED | [1] |
| 904 | FIREARMS EMERGENCY PROTECTIVE ORDER (FIREARMS EPO) | EXCLUDED | [1] |
| 906 | FIREARMS RESTRAINING ORDER (FIREARMS RO) | EXCLUDED | [1] |
| 921 | HUMAN TRAFFICKING - INVOLUNTARY SERVITUDE | EXCLUDED | [1] (και [2]) |
| 926 | TRAIN WRECKING | EXCLUDED | [3] |
| 931 | REPLICA FIREARMS (SALE,DISPLAY,MANUFACTURE OR DISTRIBUTE) | EXCLUDED | [1] |
| 932 | PEEPING TOM | EXCLUDED | [1] |
| 933 | PROWLER | EXCLUDED | [1] |
| 940 | EXTORTION | EXCLUDED | [2] |
| 942 | BRIBERY | EXCLUDED | [1] |
| 943 | CRUELTY TO ANIMALS | EXCLUDED | [3] |
| 944 | CONSPIRACY | EXCLUDED | [1] |
| 946 | OTHER MISCELLANEOUS CRIME | EXCLUDED | [3] |
| 948 | BIGAMY | EXCLUDED | [1] |
| 949 | ILLEGAL DUMPING | EXCLUDED | [1] |
| 954 | CONTRIBUTING (TO DELINQUENCY OF A MINOR) | EXCLUDED | [1] |

### Αιτιολόγηση ανά κριτήριο

#### Κριτήριο [1] — Proactive / non-victim-generated

Vice/discretionary policing (explicit στο §3): 805, 806 (πορνεία), 762 (lewd conduct — τυπικά sting operations), 932, 933 (peeping tom / prowler — patrol discovery), 865 (ναρκωτικά).

Human trafficking (822, 921): έχουν σαφές θύμα, αλλά στα δεδομένα LAPD προκύπτουν σχεδόν πάντα από πολύμηνες task-force έρευνες, όχι από μεμονωμένη κλήση για ένα περιστατικό «σήμερα, εδώ» — ενεργοποιούν και το [1] (η ίδια η ανίχνευση είναι proactive) και το [2] (η ημερομηνία/τοποθεσία καταγραφής δεν αντιστοιχεί αξιόπιστα σε πράξη μιας ημέρας/κελιού).

Όπλα/κατοχή (regulatory, όχι πράξη κατά συγκεκριμένου θύματος): 756 (weapons possession — συγκεχυμένο με «bombing» στον ίδιο κωδικό, αλλά η κατηγορία ονομάζεται ρητά possession), 906, 904 (firearms restraining/EPO), 931 (replica firearms — ρυθμιστικό αδίκημα πώλησης).

Δικαστικές/διοικητικές παραβάσεις (status offenses, όχι incident-based έγκλημα): 903 (contempt of court), 845 (registrant compliance) — η «στιγμή» εξαρτάται από πότε ο αστυνομικός ελέγχει τη συμμόρφωση, όχι πότε συμβαίνει ένα έγκλημα με νόημα spatial-temporal. (Τα 900/901/902 — παραβίαση δικαστικής/προστατευτικής εντολής — αντιμετωπίζονται ξεχωριστά ως [3], όχι [1]: βλ. οριακή περίπτωση #12 παρακάτω.)

Police-encounter offenses (προκύπτουν μέσα σε αστυνομική επαφή, δεν την προκαλούν): 437 (resisting arrest), 439 (false police report), 435, 436 (lynching/attempted — ιστορικός ορισμός: απόσπαση κρατούμενου από αστυνομική κράτηση, όχι φυλετική βία), 438 (reckless driving — τροχαίο, ρητά εξαιρούμενο), 753 (discharge firearms/shots fired — χωρίς συγκεκριμένο στόχο/θύμα, σε αντίθεση με 250/251 που παραμένουν violent).

Public-order / disturbance (ρητά εξαιρούμενα στο §3): 886, 884, 882, 880, 890 (τροχαίο), 432 (πρακτικά ανενεργός κωδικός εποχής διαμαρτυριών), 647 (throwing object at moving vehicle — traffic-safety enforcement, δεν έχει σαφές μεμονωμένο θύμα).

White-collar/administrative χωρίς σαφές θύμα-κλήση: 942 (bribery), 944 (conspiracy), 948 (bigamy), 949 (illegal dumping), 954 (contributing to delinquency) — ανακαλύπτονται μέσω έρευνας/καταγγελίας τρίτου, όχι κλήσης θύματος για συγκεκριμένο περιστατικό βλάβης.

#### Κριτήριο [2] — Spatial invalidity

Όλα τα παρακάτω είναι victim-generated (κάποιος πράγματι υπέστη ζημιά και το ανέφερε) αλλά η συντεταγμένη του incident δεν αντιπροσωπεύει το πού συνέβη η τέλεση:

- **354 THEFT OF IDENTITY** — το βαρύτερο παράδειγμα (6.22% του dataset, βλ. Consequences). Η κλοπή ταυτότητας τελείται όπου έχει πρόσβαση ο δράστης στα στοιχεία (συχνά online, άγνωστο σημείο)· η καταγεγραμμένη τοποθεσία είναι σχεδόν πάντα η διεύθυνση του θύματος, δηλαδή πού ανακάλυψε το πρόβλημα, όχι πού τελέστηκε.
- **347 GRAND THEFT/INSURANCE FRAUD** — η απάτη γίνεται μέσω αίτησης αποζημίωσης· η τοποθεσία είναι το γραφείο της ασφαλιστικής ή του θύματος.
- **649 DOCUMENT FORGERY/STOLEN FELONY, 651/652 DOCUMENT WORTHLESS** — πλαστογραφία/ακάλυπτες επιταγές, η τέλεση (πλαστογράφηση) και η ανακάλυψη (τράπεζα/κατάστημα) διαφέρουν χωρικά και χρονικά.
- **653/654 CREDIT CARDS FRAUD, 660 COUNTERFEIT, 661 UNAUTHORIZED COMPUTER ACCESS** — cyber-enabled, καμία αξιόπιστη σχέση μεταξύ σημείου χρήσης της κάρτας/λογαριασμού και σημείου καταγραφής του incident.
- **662/664/666 BUNCO (grand/petty/attempt)** — con-artist schemes, τυπικά μέσω τηλεφώνου/ταχυδρομείου· η θέση του θύματος όταν εξαπατήθηκε δεν είναι το «πού συμβαίνει» το αδίκημα με νόημα patrol allocation.
- **668/670 EMBEZZLEMENT** — διαφέρει από το «dishonest employee theft» (345/444/445, που παραμένουν property): η υπεξαίρεση συσσωρεύεται σε βάθος μηνών/ετών μέσω λογιστικών εγγραφών, όχι μία στιγμιαία πράξη σε μια ημέρα/κελί — δεν έχει νόημα ως daily-cell count.
- **940 EXTORTION** — η απειλή συνήθως επικοινωνείται εξ αποστάσεως (τηλέφωνο/email)· η τοποθεσία τέλεσης της απειλής είναι άγνωστη.
- **814 CHILD PORNOGRAPHY** — ενεργοποιεί και τα δύο κριτήρια: ανακαλύπτεται μέσω έρευνας/forensics ([1]), και η τοποθεσία καταγραφής (σημείο εκτέλεσης εντάλματος έρευνας) δεν αντιστοιχεί στο πού «συνέβη» το αδίκημα, το οποίο είναι εγγενώς διαδικτυακό/διάχυτο ([2]).

#### Κριτήριο [3] — Residual (victim-generated + spatially valid, αλλά δεν ταιριάζει σε καμία target κατηγορία)

Περνάνε και τα δύο θετικά κριτήρια ένταξης, αλλά δεν αντιστοιχούν στον ορισμό καμίας από τις 3 κατηγορίες. Δύο υποπεριπτώσεις:

(α) Δεν υπάρχει ανθρώπινο θύμα ή περιουσία/όχημά του:
- **840 BEASTIALITY, 943 CRUELTY TO ANIMALS** — δεν υπάρχει ανθρώπινο θύμα. Αμελητέος όγκος (9 και 269 περιστατικά αντίστοιχα, <0.03% συνολικά).
- **946 OTHER MISCELLANEOUS CRIME** — κατάλοιπο χωρίς εννοιολογικό περιεχόμενο, θα πρόσθετε θόρυβο σε όποια κατηγορία μπει (0.69%).
- **926 TRAIN WRECKING** — 1 μοναδικό περιστατικό στα δεδομένα, ασαφής νόμιμη κατηγορία, αμελητέα επίδραση.

(β) Υπάρχει ανθρώπινο θύμα, αλλά η φύση της πράξης δεν είναι βία, κλοπή περιουσίας, ή κλοπή οχήματος:
- **900 VIOLATION OF COURT ORDER, 901 VIOLATION OF RESTRAINING ORDER, 902 VIOLATION OF TEMPORARY RESTRAINING ORDER** — και τα τρία είναι victim-generated (το θύμα καλεί όταν ο δράστης παραβιάζει την εντολή) και spatially valid (η τοποθεσία καταγραφής αντιστοιχεί στο σημείο της παραβίασης). Αλλά η παραβίαση δικαστικής/προστατευτικής εντολής δεν είναι βία — δεν υπάρχει σωματική επαφή/απειλή ως στοιχείο του αδικήματος αυτού καθαυτού (μπορεί να είναι απλή εμφάνιση σε απαγορευμένο μέρος). Δεν ταιριάζει ούτε σε property/vehicle. Βλ. οριακή περίπτωση #12 για το γιατί αντιμετωπίζονται ενιαία τα 900/901/902 αντί να διασπαστούν.

Το συνολικό βάρος του υποκριτηρίου (α) είναι 0.72%· του (β) 1.90%. Συνολικά [3] = 2.62% του raw dataset.

## Οριακές περιπτώσεις που δυσκόλεψαν

1. **623/622/231 (battery/assault σε αστυνομικό ή πυροσβέστη):** προκύπτουν συχνά μέσα σε αστυνομική επαφή (κοντά εννοιολογικά στο 437 resisting arrest, που εξαιρείται). Αποφασίστηκε να παραμείνουν violent: υπάρχει σαφές θύμα με σωματική βλάβη, ανεξάρτητα από το αν ξεκίνησε η επαφή proactively — το κριτήριο είναι η φύση της πράξης (σωματική επίθεση), όχι ποιος την ξεκίνησε.
2. **761 (brandish weapon), 250/251 (shots fired at vehicle/dwelling):** θα μπορούσαν να θεωρηθούν weapon-possession αδικήματα (excluded) ή πράξεις με σαφή θύμα-στόχο (violent). Αποφασίστηκε violent επειδή έχουν συγκεκριμένο στόχο/θύμα που αναφέρει απειλή — διαφέρουν από ένα απλό «shots fired» χωρίς στόχο (753, που παραμένει excluded ως πιο κοντά σε proactive patrol discovery).
3. **850 (indecent exposure), 813 (child annoying), 956 (lewd letters/calls):** ασαφές αν είναι πάντα victim-reported ή αν μερικές φορές εντοπίζονται από περιπολία. Αποφασίστηκε violent (sex-offense κατηγορία) γιατί η πλειοψηφία των περιστατικών αυτού του τύπου στα δεδομένα LAPD προκύπτει από καταγγελία θύματος, σε αντίθεση με το 762 (lewd conduct), που στη νομολογία της CA συνδέεται σχεδόν αποκλειστικά με undercover επιχειρήσεις δημόσιου χώρου.
4. **351/450 (purse snatching / theft from person) vs. robbery:** εννοιολογικά κοντά στο robbery (σωματική επαφή/αρπαγή), αλλά η νομική ταξινόμηση LAPD τα βάζει ως larceny-theft, όχι robbery (καμία απειλή/όπλο ως στοιχείο του αδικήματος). Παρέμειναν property για συνέπεια με το UCR.
5. **940 (extortion):** θα μπορούσε να θεωρηθεί violent (βασίζεται σε απειλή), αλλά η ουσιαστική ζημιά είναι οικονομική και η απειλή συνήθως επικοινωνείται εξ αποστάσεως, χωρίς αξιόπιστη τοποθεσία τέλεσης. EXCLUDED [2], όχι property όπως στην πρώτη εκδοχή αυτού του ADR.
6. **822/921 (human trafficking):** παρότι έχουν σαφές θύμα, στα δεδομένα LAPD αυτά τα cases προκύπτουν σχεδόν πάντα από πολύμηνες έρευνες task force, όχι από μεμονωμένη αναφορά περιστατικού «σήμερα, εδώ» — η χρονική σήμανση (`occurrence_date`) δεν αντιστοιχεί αξιόπιστα στη στιγμή του αδικήματος. EXCLUDED [1]+[2].
7. **946 «OTHER MISCELLANEOUS CRIME»:** κατάλοιπο χωρίς εννοιολογικό περιεχόμενο· η ένταξή του σε οποιαδήποτε κατηγορία θα πρόσθετε θόρυβο. EXCLUDED residual.
8. **487 (boat stolen):** δεν είναι «motor vehicle» υπό τη στενή έννοια MVT του UCR (σκάφος, όχι αυτοκίνητο/μοτοσυκλέτα)· ταξινομήθηκε property αντί για vehicle, ως γενικό stolen-property αδίκημα.
9. **480/485 (bike stolen/attempt):** το UCR ιστορικά κατατάσσει την κλοπή ποδηλάτου ως larceny-theft, όχι motor vehicle theft. Ταξινομήθηκαν property, ενώ το 522 (κλοπή μηχανοκίνητων scooters) παρέμεινε vehicle γιατί το ίδιο το κείμενο του κωδικού το ομαδοποιεί ρητά με vehicle theft.
10. **345/444/445 (dishonest employee theft) vs. 668/670 (embezzlement):** και τα δύο είναι «κάποιος έμπιστος υπάλληλος κλέβει από τον εργοδότη», αλλά διαφέρουν στη φύση της πράξης. Το dishonest-employee theft αφορά κλοπή φυσικού αγαθού σε συγκεκριμένη χρονική στιγμή/τοποθεσία (καταγράφεται σωστά χωρικά) — παρέμεινε property. Το embezzlement αφορά χρηματική εκτροπή μέσω λογιστικών εγγραφών, συχνά ανιχνεύεται μήνες μετά από audit — EXCLUDED [2], καμία μεμονωμένη ημέρα/κελί δεν αντιστοιχεί ουσιαστικά στην τέλεση.
11. **649 (document forgery) vs. 470/471/473-475 (till tap / coin machine theft):** και τα δύο θα μπορούσαν να μοιάζουν με «financial crime» αλλά το till tap/coin machine theft είναι φυσική κλοπή μετρητών σε συγκεκριμένο μηχάνημα/τοποθεσία τη στιγμή που συνέβη — παρέμειναν property. Το forgery αφορά την παραγωγή/χρήση πλαστού εγγράφου, όχι απαραίτητα στο σημείο ανακάλυψης — EXCLUDED [2].
12. **900 (violation of court order) vs. 901/902 (violation of restraining/temporary restraining order):** η πρώτη εκδοχή αυτού του ADR έβαλε τα τρία μαζί σε EXCLUDED [1] («δικαστική/διοικητική παράβαση»). Μια ενδιάμεση αναθεώρηση δοκίμασε να τα διασπάσει — 900 → violent, 901/902 → EXCLUDED [1] — με το σκεπτικό ότι το 900 είναι καθαρά victim-generated (το θύμα καλεί όταν ο δράστης παραβιάζει μια συγκεκριμένη εντολή) ενώ τα 901/902 συνδέονται πιο σφιχτά με compliance-checks. Αυτή η διάσπαση απορρίφθηκε, για δύο λόγους:
    - **Artifact κινδύνου:** ποιος κωδικός καταγράφεται (900 γενικός «court order» vs. 901/902 ρητά «restraining order») είναι απόφαση του αστυνομικού/εισαγγελέα τη στιγμή της καταγραφής, όχι κάτι που αντανακλά διαφορά στη φύση του συμβάντος ή στη γεωγραφία του. Τα τρία περιγράφουν ουσιαστικά το ίδιο αδίκημα (κάποιος παραβιάζει μια δικαστική εντολή προστασίας) με διαφορετικό διοικητικό label. Μια ταξινόμηση που βάζει το 900 σε μια κατηγορία και το 901/902 σε άλλη θα παρήγαγε χωρικό σήμα που εξαρτάται από καταγραφική συνήθεια (ποιος κωδικός προτιμάται σε ποιο τμήμα/βάρδια) αντί από γεωγραφία — ακριβώς το είδος artifact που το §4 του problem statement θέλει να αποφύγει.
    - **Η παραβίαση δικαστικής εντολής δεν είναι βία.** Ανεξάρτητα από το victim-generated status, το 900/901/902 δεν έχει σωματική επαφή/απειλή ως στοιχείο του αδικήματος αυτού καθαυτού (μπορεί να είναι απλή εμφάνιση σε απαγορευμένο μέρος, χωρίς καμία αλληλεπίδραση με το θύμα). Η ένταξή του στο `violent` θα αλλοίωνε το νόημα της κατηγορίας — θα αναμείγνυε «ένταση σωματικής βίας» με «ένταση παραβίασης προστατευτικής εντολής», δύο εννοιολογικά διαφορετικά φαινόμενα με πιθανώς διαφορετική χωρική δομή.

    Απόφαση: και τα τρία (900, 901, 902) → EXCLUDED [3] (residual — περνάνε τα δύο θετικά κριτήρια, αλλά δεν ταιριάζουν στον ορισμό του `violent`). Αντιμετωπίζονται ενιαία, ακριβώς για να αποφευχθεί το administrative artifact: όποιο κριτήριο εφαρμόζεται σε ένα, εφαρμόζεται και στα άλλα δύο.

## Comparability — μην συγκρίνεις απευθείας με UCR Part I violent

Η κατηγορία `violent` δεν ταυτίζεται με το UCR Part I violent crime (homicide, rape, robbery, aggravated assault). Περιλαμβάνει επιπλέον simple assault/battery (**624**, **626**) και brandish weapon (**761**) — codes που το UCR κατατάσσει ως Part II, όχι Part I. Ο λόγος είναι εννοιολογικός, όχι στατιστικός: αυτά τα codes περνάνε και τα δύο κριτήρια ένταξης (victim-generated, spatially valid) το ίδιο καθαρά όσο τα Part I codes, και η εξαίρεσή τους θα ήταν αυθαίρετη με βάση μόνο τη νομική βαρύτητα, όχι το κατά πόσο αποτυπώνουν χωρικό ρίσκο.

Συνέπεια: κάθε σύγκριση PAI/PEI ή hit-rate του `y_violent` με νούμερα από τη βιβλιογραφία predictive policing (που τυπικά χρησιμοποιούν στενά Part I violent) δεν είναι απευθείας συγκρίσιμη — το δικό μας `y_violent` έχει μεγαλύτερο, πυκνότερο πληθυσμό βάσης (624/626 μόνα τους είναι >12% του raw dataset, βλ. Top-25 πίνακα παρακάτω), που τυπικά παράγει καλύτερα PAI/PEI από ένα στενό Part I violent target επειδή τα simple assault/battery incidents έχουν ισχυρότερο spatial clustering (near-repeat στο ίδιο νοικοκυριό/γειτονιά) απ' ό,τι π.χ. robbery. Αυτό πρέπει να αναφέρεται ρητά σε κάθε σύγκριση με εξωτερική βιβλιογραφία στη Φάση 5 (μετρικές) και τη Φάση 8 (documentation) — βλ. `docs/01-plan.md` Φάση 8.

## Alternatives considered

| Εναλλακτική | Γιατί απορρίφθηκε |
|---|---|
| Χρήση του υπάρχοντος `crime_parent_map.json` / `crime_group_label.json` του v1 (17 ομάδες) | Σχεδιάστηκε για διαφορετικό σκοπό (17-class classification target), συμπεριλαμβάνει post-hoc-συνδεδεμένες κατηγορίες (π.χ. «Traffic», «Public Disturbance») που το v2 αποκλείει εξ ολοκλήρου. Θα απαιτούσε μετασχηματισμό ούτως ή άλλως. |
| 4η κατηγορία «other in-scope» για ό,τι δεν χωράει καθαρά σε violent/property/vehicle | Απορρίφθηκε ρητά στο §3 του problem statement (μόνο 3 target κατηγορίες). Ό,τι δεν χωράει καθαρά πάει σε EXCLUDED, όχι σε κατάλοιπο target. |
| Συμπερίληψη simple assault/battery (624-627) στο violent μόνο ως ξεχωριστή sub-κατηγορία «minor violent» | Πρόσθετη πολυπλοκότητα χωρίς όφελος στο multi-target σχήμα του §3, που ορίζει μόνο violent/property/vehicle. |
| Αποκλεισμός sex offenses εξ ολοκλήρου λόγω αβεβαιότητας reporting timing | Θα αφαιρούσε ~2-3% ουσιαστικά victim-generated περιστατικών χωρίς σαφή λόγο· η πλειοψηφία τους έχει καθαρό reporting pattern. |

## Consequences

Ευκολότερο: ρητό, ελεγχόμενο mapping code→category έτοιμο για `int_crime_taxonomy`· κάθε απόφαση τεκμηριωμένη, άρα ελέγξιμη σε test (`SELECT DISTINCT crime_code WHERE category IS NULL` πρέπει να επιστρέφει 0 γραμμές).

Δυσκολότερο: ~14.10% των raw περιστατικών αποκλείονται πλήρως από το target (όχι ~6% όπως στην πρώτη εκδοχή αυτού του ADR) — το `fct_incident` θα φιλτράρει αυτές τις γραμμές πριν μπουν στο panel. Συγκεκριμένα, το 354 THEFT OF IDENTITY μόνο του είναι 6.22% του dataset — η αφαίρεσή του αλλάζει αισθητά το μέγεθος και τη σύνθεση της κατηγορίας `property` σε σχέση με την πρώτη εκδοχή.

Ποσοστά εντός scope (υπολογισμένα από `reference/source/Crime-Data-LAPD.csv`, στήλη `Crm Cd`, 1.004.847 raw γραμμές, πριν οποιοδήποτε cleaning/dedup· 900/901/902 ενιαία σε [3] — βλ. οριακή περίπτωση #12):

Προσοχή σε αυτά τα ποσοστά: υπολογίστηκαν σε ολόκληρο το raw αρχείο (2020-01-01 έως 2024-12-30), που περιλαμβάνει την περίοδο της NIBRS μετάβασης της LAPD (Μάρτιος 2024+) — βλ. `docs/decisions/ADR-003-reporting-delay-and-ingestion.md`, §Data provenance and discontinuity. Στο διάστημα εκείνο το `violent` καταρρέει σε ~5% της κανονικής τιμής του (artifact, όχι πραγματική μείωση), γεγονός που τραβάει προς τα κάτω το μερίδιο `violent` στον πίνακα παρακάτω. Περιορισμένο στο usable range 2020-2023 (το εύρος που πραγματικά χρησιμοποιείται για modeling, ADR-003 §A5), η σύνθεση είναι διαφορετική: violent 32.15%, property 28.60%, vehicle 25.02%, excluded 14.23% — το violent μερίδιο είναι ~2 ποσοστιαίες μονάδες υψηλότερο απ' ό,τι δείχνει ο πίνακας παρακάτω. Η ταξινόμηση code→category αυτού του ADR δεν επηρεάζεται (είναι ανεξάρτητη χρονικού διαστήματος) — μόνο τα ποσοστά διαφέρουν ανάλογα με το ποιο υποσύνολο γραμμών μετριέται.

| Κατηγορία | Πλήθος | % |
|---|---|---|
| violent | 303.598 | 30.21% |
| property | 294.097 | 29.27% |
| vehicle | 265.496 | 26.42% |
| **σύνολο εντός scope** | **863.191** | **85.90%** |
| EXCLUDED — κριτήριο [1] μόνο (proactive) | 32.744 | 3.26% |
| EXCLUDED — κριτήριο [2] μόνο (spatial invalidity) | 81.757 | 8.14% |
| EXCLUDED — και τα δύο κριτήρια ([1]+[2], codes 814/822/921) | 872 | 0.09% |
| EXCLUDED — κριτήριο [3] (residual, εκτός ορισμού κατηγοριών· incl. 900/901/902) | 26.283 | 2.62% |
| **σύνολο EXCLUDED** | **141.656** | **14.10%** |

Αυτός ο πίνακας είναι ο ίδιος διαμερισμός που κωδικοποιείται στο πεδίο `exclusion_criterion` του `conf/crime_taxonomy.yml` (`null|1|2|both|3`). `tests/test_crime_taxonomy.py` επιβεβαιώνει ότι τα δύο συμφωνούν σε πλήθος ανά κατηγορία, ώστε το ADR να μην μπορεί να «ξεσυγχρονιστεί» σιωπηρά από το yml.

Το κριτήριο [2] (spatial invalidity) αφαιρεί περισσότερο όγκο (8.14%) από το κριτήριο [1] (3.26%) — αντίστροφο από ό,τι θα περίμενε κανείς αν σκεφτόταν μόνο «proactive policing» ως τον κύριο λόγο αποκλεισμού. Αυτό δικαιολογεί την προσθήκη του δεύτερου κριτηρίου: χωρίς αυτό, το ADR θα άφηνε μέσα ένα ουσιαστικό, όχι περιθωριακό, κομμάτι μη-χωρικά-έγκυρου σήματος (κυρίως το 354, μόνο του 6.22%). Το κριτήριο [3] (2.62%) είναι κατά το μεγαλύτερο μέρος του (1.90 από τα 2.62 ποσοστιαίες μονάδες) η ομάδα 900/901/902 — μεγαλύτερο βάρος από την «κλασική» residual ομάδα χωρίς ανθρώπινο θύμα (0.72%).

Top-25 κωδικοί κατά συχνότητα (raw counts, `reference/source/Crime-Data-LAPD.csv`):

| Code | Περιγραφή | % | Κατηγορία |
|---|---|---|---|
| 510 | VEHICLE - STOLEN | 11.46% | vehicle |
| 624 | BATTERY - SIMPLE ASSAULT | 7.45% | violent |
| 330 | BURGLARY FROM VEHICLE | 6.32% | vehicle |
| 354 | THEFT OF IDENTITY | 6.22% | **EXCLUDED [2]** |
| 740 | VANDALISM - FELONY | 6.08% | property |
| 310 | BURGLARY | 5.76% | property |
| 440 | THEFT PLAIN - PETTY | 5.35% | property |
| 230 | ASSAULT WITH DEADLY WEAPON, AGGRAVATED ASSAULT | 5.33% | violent |
| 626 | INTIMATE PARTNER - SIMPLE ASSAULT | 4.65% | violent |
| 420 | THEFT FROM MOTOR VEHICLE - PETTY | 4.11% | vehicle |
| 331 | THEFT FROM MOTOR VEHICLE - GRAND | 3.68% | vehicle |
| 341 | THEFT-GRAND | 3.50% | property |
| 210 | ROBBERY | 3.22% | violent |
| 442 | SHOPLIFTING - PETTY THEFT | 3.07% | property |
| 745 | VANDALISM - MISDEMEANOR | 2.52% | property |
| 930 | CRIMINAL THREATS - NO WEAPON DISPLAYED | 1.92% | violent |
| 888 | TRESPASSING | 1.83% | **EXCLUDED [1]** |
| 761 | BRANDISH WEAPON | 1.45% | violent |
| 236 | INTIMATE PARTNER - AGGRAVATED ASSAULT | 1.26% | violent |
| 901 | VIOLATION OF RESTRAINING ORDER | 1.17% | **EXCLUDED [3]** |
| 956 | LETTERS, LEWD - TELEPHONE CALLS, LEWD | 0.87% | violent |
| 480 | BIKE - STOLEN | 0.82% | property |
| 946 | OTHER MISCELLANEOUS CRIME | 0.69% | **EXCLUDED [3]** |
| 900 | VIOLATION OF COURT ORDER | 0.63% | **EXCLUDED [3]** |
| 662 | BUNCO, GRAND THEFT | 0.62% | **EXCLUDED [2]** |

Σχόλιο στα κατ' εξοχήν ζητούμενα codes: **624** (battery-simple assault, 7.45%) και **626** (intimate-partner simple assault, 4.65%) παραμένουν violent — victim-generated και spatially valid, όπως ζητήθηκε ρητά. **740/745** (vandalism felony/misdemeanor, 6.08%+2.52%) παραμένουν property — ίδιος λόγος. **943** (cruelty to animals, 0.03%) παραμένει residual exclusion (no human victim), αμελητέο σε όγκο. **761** (brandish weapon, 1.45%) παραμένει violent (σαφής στόχος/θύμα). **900/901/902** (violation of court/restraining order, συνολικά 1.90%) αντιμετωπίζονται ενιαία ως EXCLUDED [3] — victim-generated αλλά όχι βία, βλ. οριακή περίπτωση #12.

Επανεξέταση αν: προκύψει ADR-level αμφισβήτηση για συγκεκριμένη οριακή κατηγορία (π.χ. αν η fairness ανάλυση της Φάσης 5 δείξει συστηματική μεροληψία στην ταξινόμηση sex offenses ή battery-on-officer codes, ή αν αποδειχθεί ότι κάποιο κριτήριο [2] αδίκημα έχει στην πραγματικότητα αξιόπιστη spatial σήμανση σε αυτό το dataset συγκεκριμένα). Κάθε τέτοια αλλαγή περνάει από νέο ADR, όχι σιωπηρή τροποποίηση του mapping.

## Threats to validity — αδικήματα εντός scope με γνωστή υπο-αναφορά

Τα παρακάτω παραμένουν εντός scope (περνούν και τα δύο κριτήρια: είναι victim-generated και spatially valid), αλλά έχουν τεκμηριωμένο στη βιβλιογραφία πρόβλημα under-reporting που το μοντέλο δεν μπορεί να διορθώσει — το `y_violent`/`y_property` counts αντανακλά αναφερθέντα περιστατικά, όχι την πραγματική επίπτωση εγκληματικότητας:

- **Ενδοοικογενειακή βία (626 intimate partner simple assault, 236 intimate partner aggravated assault, 763 stalking):** γνωστά υψηλά ποσοστά μη αναφοράς λόγω φόβου αντιποίνων, οικονομικής εξάρτησης από τον δράστη, ή δυσπιστίας προς το σύστημα. Η χωρική κατανομή αυτών των codes πιθανόν αντανακλά όχι μόνο πού συμβαίνει το φαινόμενο αλλά και πού οι κάτοικοι αισθάνονται ασφαλείς να καλέσουν αστυνομία.
- **Σεξουαλικά αδικήματα (121/122 rape, 815/820/821 sexual assault variants, 860 battery with sexual contact):** το ποσοστό μη αναφοράς σε αυτή την κατηγορία είναι από τα υψηλότερα σε όλο το ποινικό φάσμα κατά τη σχετική βιβλιογραφία (victimization surveys έναντι police reports).
- **Simple assault μεταξύ γνωστών (624, 625):** χαμηλότερη αναφορά όταν δράστης και θύμα έχουν προϋπάρχουσα σχέση, σε σχέση με επιθέσεις από αγνώστους.

Πρακτική συνέπεια: το μοντέλο θα μαθαίνει και θα προβλέπει την ένταση αναφερθείσας εγκληματικότητας, όχι την πραγματική. Αυτό δεν είναι λόγος αποκλεισμού (θα ήταν ασυνεπές — κάθε administrative crime dataset έχει αυτόν τον περιορισμό, δεν είναι σφάλμα μεθοδολογίας του v2 αλλά εγγενής περιορισμός της πηγής δεδομένων). Καταγράφεται εδώ ώστε να αναφέρεται ρητά στο model card (Φάση 7) και στη fairness ανάλυση (Φάση 5, §8 του problem statement): αν το μοντέλο συστηματικά υποεκτιμά την ένταση σε περιοχές με γνωστά χαμηλά ποσοστά αναφοράς, αυτό είναι περιορισμός των δεδομένων, όχι του μοντέλου — αλλά πρέπει να αναφέρεται, όχι να αγνοείται.

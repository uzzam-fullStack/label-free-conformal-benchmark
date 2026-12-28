# Departures from the registered plans

This is Table S13 of the paper's supplement. No departure changed a registered prediction, test or threshold after its results were seen.

| Date (2026) | What happened | Effect on the results |
| --- | --- | --- |
| 27 Nov | One control in a training run missed its limit. A neural network trained again on another machine agreed with the first on 96% to 97% of predictions, and the limit was 99% | We kept the first network for all main results. This was disclosed in the second registration |
| 6 to 16 Dec | The second plan left some technical details open. We fixed them in dated notes before each run | None on predictions, tests or thresholds |
| 8, 10, 11 and 16 Dec | Four runs stopped at their input check, because a file was missing | None. No analysis had started, and each run was then done once with all files |
| 9 Dec | PC-hard’s coverage exceeded the model’s accuracy in 25 of 68,700 checks. All 25 came from exact ties between two classes, with only 50 unlabelled examples | The limit in Section 3.3 assumes no exact ties. No conclusion changes |
| 11 Dec | Conf-OT failed its registered check | Its tests were dropped, as the plan required. The second round has 23 tests with p-values instead of 24 |
| 16 Dec | Before the last run, we decided to keep sixteen settings that belong to two groups in both of them | Four registered analyses count these settings twice: the warning signals, the check of ECP’s limit, the check of WCP where old and new examples are hard to tell apart, and the rule for choosing a method. All other totals count them once |
| By 27 Dec | Four exploratory analyses of the second plan were not carried out: conformal prediction with kernel mean matching, a method for shifts between subjects in exam questions (DS-CP), shifts between single exam subjects, and curves of coverage against set size | None on registered tests |
| After 27 Dec | We added the analyses that Section 4.4 lists as exploratory | They are marked as exploratory wherever they appear |
| 6 to 28 Dec | The second plan says that the code of each run is added to this repository before the run. We added the code of runs C1 to C5d after the last run instead | None on the results. The plan itself was registered before the first of these runs, and each executed notebook contains the code as it ran |

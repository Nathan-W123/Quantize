# S6. How the test molecules shaped the program, and when the rules were fixed

Dates come from the version history of the project; times are UTC. Errors are mean rms bond errors of test molecules in the version of that day.

*In short.* No parameter was fitted to the test molecules, but they were not unseen. The sections below give the details.

- Their scores were in view when the meaning of σₓ (26–27 November), the bond classes (1–4 December), and the data weights and default targets (17–25 December) were settled.
  All 19 were used to accept the final offsets (29 December).
- The two sparse data sets and the first rule of the comparison were written down on 29 December, before any comparison from the final runs was read, but not blindly. Earlier
  versions of the main comparison had been read on many of the molecules, and before the first rule a test with sparse data on formaldehyde at HF had shown larger errors for the
  hybrid than for separate predicates.
- The rules were changed after each of six rounds of review by an AI assistant, recorded between 29 December, 23:39 and 30 December, 02:43; the rule for "more accurate" has not changed since. Table 4 changed twice later (below: 30 December, 05:03, and 31 December). No outside spectroscopist has reviewed the work.
- Sparse data became the main question on 31 December at 03:09, after the HF results with the full data had been read (30 December, 13:20) and before any final run with sparse data had started.
- An interval over molecules speaks about a population of similar molecules, but ours were chosen because data and references exist, and their scores shaped the program, so the stated
  coverage of the intervals is not guaranteed.

## What was decided with scores of test molecules in view

| date (2026) | molecules added | decisions of the same period |
|---|---|---|
| 26–27 Nov | formaldehyde, ketene, pyrimidine, sulfur dioxide, thioformaldehyde, thiophene | present meaning of σₓ, Eq. (5) |
| 2 Dec | – | only bonds are given targets: with the angles pinned as well, the hybrid's mean errors over ten test molecules went from 3.47 to 3.60 mÅ and 0.32 to 0.35° at HF, and from 2.02 to 1.98 mÅ and 0.190 to 0.188° at B3LYP |
| 1–4 Dec | formic acid, thiazole, aziridine, acrolein, maleic anhydride, pyridine, benzene | classes kept as pairs of elements, not split by bond order (see below) |
| 17–18 Dec | – | six C–S references added after the offsets had hurt the sulfur rings (three molecules, B3LYP 3.27 to 2.65 mÅ); class offsets and correlated weights become defaults; MP2 targets found better than class offsets (HF, 13 molecules, 3.20 to 2.21 mÅ; B3LYP, five, 1.29 to 0.95) but not made the default |
| 24–25 Dec | cyclopropanone, furan, 1,2,4-triazole, oxazole, hydrazoic acid | a narrower prior tried and dropped; MP2 targets found no better under another data weighting (B3LYP, ten, 0.69 to 0.78 mÅ); class offsets stay the default |
| 29 Dec | dimethyl ether | offsets refitted on equilibrium references; final version |

- *Prior widths.* 20 and 7 mÅ are estimates of each level's own bond error before any offset, the program's defaults by level since 9 November (ef732c6). They were set early on nine molecules, the four also in the offsets pool and the five without an equilibrium reference (not fitted for the paper, see 2 January 2027 below), and have not changed. A
  narrower width, set molecule by molecule, was tried at B3LYP under another data weighting and dropped: the mean error of the 19 molecules then scored (not
  the present 19) rose from 1.05 to 1.15 mÅ, with ten of the present test molecules worse (1.08 to 1.29) and four of five others better.
- *Data weights.* Several ways of weighting the constants were tried. The main fits use the one the program had when the comparison was fixed, Eq. (7), although others gave smaller errors. The hybrid's mean errors in mÅ, under Eq. (7) and under the trial weighting:

| date | trial | level, molecules | Eq. (7) | trial | why it was not adopted |
|---|---|---|---:|---:|---|
| 18 Dec | the 0.1% floor on the whole uncertainty | HF, 13 test molecules | 2.93 | 1.25 | adopted, with a check fixed in advance, and undone the same day when the check failed (next two rows) |
| | | HF, four molecules of the offsets pool | 1.64 | 1.87 | rms z rose to 1.83 |
| | | B3LYP, those four and five test molecules | 0.87 | 1.22 | |
| 18–24 Dec | independent error from the scatter between isotopologues | HF, 17 molecules | 2.62 | 1.88 | failed its preset rule at both levels: one bond off by more than three standard deviations at HF, no gain at B3LYP |
| | | B3LYP, nine molecules | 0.87 | 0.94 | |
| | | HF, three new molecules | 2.48 | 1.87 | |
| | | B3LYP, the same three | 1.52 | 1.40 | gain below the preset 10% |
| 24 Dec | independent error from the difference between the HF and B3LYP corrections | HF, 15 molecules | 2.73 | 1.31 | ozone off by 3.3 standard deviations; needs corrections at a second level |
| | | B3LYP, 15 molecules | 1.33 | 1.06 | |
| | | B3LYP, four molecules not used to design it | 1.65 | 1.00 | better on all four, but the stated uncertainties stayed too large for its preset rule |
| 25 Dec | the same with fully shared errors and the electronic term | B3LYP, 19 molecules | 1.39 | 0.77 | the program's default was not changed |
| | | B3LYP, the ten test molecules among them | 1.87 | 0.69 | |
| | | B3LYP, benzene, maleic anhydride, hydrazoic acid | 1.72 | 1.10 | benzene became worse, 0.37 to 0.63 |

  The scatter weighting had met both of its preset rules in one test: at B3LYP on 24 Dec, three rings went from 2.51 to 1.87 mÅ and twelve molecules from 1.28 to 1.17. It was not made the default because of the HF result for ozone and because water became worse at B3LYP (0.07 to 1.03 mÅ).

  Separate predicates were not fitted with these trial weightings, so they say nothing about the comparison of this paper. They do say that Eq. (7) is not the weighting with the smallest known errors at either level. The shared-error weights of the paper rest on the same idea as the last trials, so an improvement of the hybrid's own error with them was to be expected when they were added.
- *Offsets.* The final offsets use equilibrium structures only; an earlier version had used some substitution and effective structures. The rule, set beforehand, was to adopt the new table if the mean
  error of the test molecules' bond targets, before any fit, did not rise at either level. It fell from 17.35 to 14.42 mÅ at HF and from 4.94 to 4.41 mÅ at B3LYP (without sulfur
  dioxide, 11.43 to 8.34 and 3.39 to 2.83). These scores were computed twice: the first time pyrrole's reference had been dropped because of a fault in its coordinates (14.58 and 4.39 mÅ); with the fault
  mended they are those given. The rule is met either way.
- *Bond order.* On twelve test molecules, splitting the classes by bond order changed the hybrid's mean error from 3.54 to 3.14 mÅ at HF and from 1.87 to 1.93 mÅ at B3LYP. With five more C–C references the split passed a test fixed in advance (3.54 to 3.28 and 1.87 to 1.78 mÅ), while the same references without the split
  made matters worse (3.86 and 1.90 mÅ). The split was not adopted because it would have needed a bond-order step the program did not have. The final pool contains those five references without the split, by a rule that takes every molecule of the source that qualifies; that this had been the worse variant was known.
- *C–S offset.* Adding the C–S references helped the sulfur rings but raised the error of thioformaldehyde, whose bond is C=S: 0.71 to 1.58 mÅ at HF and 0.97 to 1.79 at B3LYP.
- *Sparse data.* Both sparse sets were fixed before the runs of this paper, but not blindly. By the project's log they were written down before any run with them (D-494, recorded with the code on 29 December at 21:41, 961b3dd).
  The test of that code on formaldehyde at HF, the same evening, gave larger errors for the hybrid than for separate predicates: 1.6 against 0.3 mÅ with single substitution, 2.0 against 0.3 with the parent alone.
  This was known when the first rule was written (23:07) and when sparse data became the main question. In November, before separate predicates were run on sparse data, five test molecules had been fitted with one to three species: the hybrid improved on the theory's bonds in 9 of 10 cases, but in formaldehyde from the parent alone the bond error fell only from 14.15 to 8.57 mÅ while the angle error rose from 0.15 to 1.48°.
- *Electronic term.* On 25 Dec the source of every reference was read for whether it includes the electronic term: at least 16 of the 19 molecules then scored do, water does not, and ozone and sulfur dioxide could not be settled. The program's default was left without the term. The main fits were first set up without it too; it was added, on the author's decision, before any comparison had been read. In a development version with another data weighting, measured g tensors changed the hybrid's bond error by −0.18 mÅ (formaldehyde), −0.51 (thioformaldehyde), −0.03 (sulfur
  dioxide), +0.18 (ozone) and +0.01 (water).

- *Stated uncertainties.* The hybrid's rms z was known from earlier versions: at HF 0.51 (18 Dec, 13 test molecules), 1.07 (18 Dec, four molecules of the offsets pool), 0.66 (24 Dec, 15 molecules) and 0.28 (24 Dec, three added molecules); at B3LYP 0.46 (18 Dec, nine molecules, and again 29 Dec, 19 molecules).

## Earlier results of the main comparison

What was known about the hybrid against separate predicates before the rules below were written. The versions differ from the final one in offsets, data weights and, before 29 Dec, in the weights of the separate predicates.

| date | molecules and version | hybrid (mÅ) | separate predicates (mÅ) |
|---|---|---:|---:|
| late Nov | first six test molecules, both levels, with and without offsets | ahead on 16 of 24 | ahead on 8 |
| 4 Dec | 13 test molecules, no offsets, HF | 5.08, ahead on 10 | 7.64, ahead on 3 |
| 4 Dec | the same, B3LYP | 3.06, ahead on 8 | 3.54, ahead on 5 |
| 4 Dec | water, ozone, vinyl fluoride and chlorofluoromethane, which are not test molecules, HF and B3LYP | ahead on 6 of 8 | ahead on 2 (HF water 0.17 against 0.59, HF ozone 2.88 against 3.15) |
| 29 Dec, 19:43 | earlier offsets, the hybrid's data weights for both, HF: formaldehyde | 0.42 | 0.19 |
| | formic acid | 1.45 | 7.43 |
| | ketene | 1.23 | 0.83 |
| | thioformaldehyde | 0.63 | 1.11 |
| 29 Dec | formaldehyde at HF, sparse data: single substitution | 1.64 | 0.28 |
| | parent alone | 1.97 | 0.27 |

Also known were the hybrid's own B3LYP errors on 29 Dec, with the earlier offsets: 1.87 mÅ on average for ten test molecules, benzene 0.37, maleic anhydride 1.11 and hydrazoic acid 3.68.

After the last two rows a prediction was written down (29 Dec, before any other sparse-data run): over the 18 molecules the hybrid's mean error with sparse data is not worse than that of separate predicates. At HF this held against separate predicates as run, with both sparse sets and both kinds of target (17 molecules, Table 6 of the paper); the differences are smaller than their intervals.

## The rules, version by version

Times are those of the commit that holds each version.

| recorded | what changed | known at the time |
|---|---|---|
| 29 Dec, 23:07 (fbd30a5) | first version: hybrid against separate predicates with the same data weights, both kinds of target; 95% interval (the wider of paired t and bootstrap) over molecules; "more accurate" only if it excludes zero, otherwise "not distinguishable"; no correction for several comparisons | the results listed above, and near-final results at both levels for water, formaldehyde and dimethyl ether |
| 29 Dec, 23:39 (3504d7b) | after review round 1: matched diagonal prior, no prior, tight MP2 predicates, other floors, a test of the covariance on the reference pool; single substitution joins as a primary comparison; "equivalent" for an interval within 0.5 mÅ | the same |
| 29 Dec, 23:44 (41ea600) | separate predicates held in symmetry reported beside the version as run | on formaldehyde at HF, holding the symmetry raised their error from 0.17 to 0.39 mÅ (hybrid 0.38) |
| 30 Dec, 00:08 and 00:10 (42480b8, b7f0980) | after round 2: verdicts from intervals adjusted for six comparisons; the 0.5 mÅ margin replaced by 10% of the error of the separate predicates; both versions of these must agree; shared-error weights, electronic term and published corrections added; repeats without the disputed references; simulation of the comparisons | also the hybrid's own HF errors for acrolein and oxazole, read from the logs of the runs |
| 30 Dec, 00:45 (5739a47) | after round 3: eight comparisons (single substitution with shared-error weights added); a verdict is a direction only, "equivalent" and the margin are dropped, every comparison gives a limit; repeats with the electronic term; the correlation test gives both priors free width factors, because its earlier form preferred the surface in 41–55% of simulated cases without correlation | also the hybrid's own HF errors for hydrazoic acid (8.7 mÅ) and vinyl fluoride (3.6 mÅ) |
| 30 Dec, 01:27 (1e21e2c) | after round 4: a verdict with Eq. (7) must also hold with the shared-error weights, and one with MP2 targets also against MP2's angles; the correlation test gets a third competitor, random forces; averages with and without the references that miss their own constants by more than 0.05%; the matched diagonal prior becomes question 1(b), without a verdict; "a verdict that reverses" in a repeat "is withdrawn", and "we call a bound small if it is below 0.5 mÅ" | the same |
| 30 Dec, 01:48 (9a72b86) | the author's decisions: the electronic term goes into the main fits, the minimiser takes exact steps, and a few unseen molecules are added. All runs were started again at this commit, when 76 of the first 117 had finished; those are kept and were not read further | the same |
| 30 Dec, 02:03 and 02:09 (6ec6d11, 1bc640a) | after round 5: one rule for all six comparisons that can be decided (Sec. 3.9), because text, code and simulation had come to state different ones; separate predicates with class widths join as a rival the hybrid must beat; the correlation test, with its four possible answers, is replaced by one estimated number, first on a scale from 0 to 1 and then on the scale of Eq. (8), because on the first the inverse Hessian and independent forces both gave 1; ammonia and dioxirane leave its main version; question 4 loses its yes or no; repeats no longer withdraw a verdict, and the 0.5 mÅ of round 4 is dropped (neither change was noted here until round 6) | also theory results without any fit from the new runs |
| 30 Dec, 02:16 (a7ede8d) | the list of the six unseen molecules, fixed before any calculation on them; they get means and intervals, no verdict, and are never averaged with the 19 | also theory results without any fit from the new runs |

| 30 Dec, 02:36 and 02:43 (499a656, 66037cf) | after round 6: the limit is defined (main version, and the version that allows most), because "the largest difference inside the interval" had not said which of six or eight intervals; a loss to one version with both weightings is named; the advice for each outcome is written down with 1 mÅ as the smallest difference that matters, which replaces the 0.5 mÅ of round 4; the correlation test gets a common error for each kind of angle, because simulations showed that such an error moves t from 2 to about 1.2; both priors of 1(b) are also compared at the size of the pool's errors; repeats with the bond targets before the ring step and with class widths without ammonia; references are judged by how far the constants move a bond | also theory results without any fit from the new runs, and from them the errors of the bond targets before and after the ring step |
| 30 Dec, 05:03 (1951e8d) | after an independent check of the analysis scripts: question 2(b) at the size of the errors is asked with class offsets only, because MP2 targets have no reference pool (a correction of Table 4); a molecule whose nearly linear angle allows no matched diagonal prior goes without that one comparison and is named (one of the blind six, none of the 19) | nothing new |

*The blind test.* Its list came from a search of open sources, which gave 13 candidates that this project had never named (propane had been, and is therefore out). The rule that picked
six of them (S2) uses only what the sources print, no calculation. The references of cyclopropenone and propadienylidene were known to be the least certain, and peroxyformic acid was expected to fail at HF, before any calculation on them.

*A change of focus, not of rules.* On 31 December the author made sparse data the main question and put it in the title. The HF results with the full data had been read by then (undecided), no sparse-data run of the final version had started, and the formaldehyde test above was known. The sets, the rule and the six comparisons stayed as they were. The questions were renumbered with it: 1(a), 1(b), 2 and 3 in the table above are now 2(a), 2(b), 3 and 1.

No comparison from the final runs had been read when any version was recorded, and the correlation test had never been run on real errors. One more score of the hybrid alone was seen in the log of the runs on 30 December at about 04:20 UTC, that of maleic anhydride at HF, without another method's beside it. The HF results of the final runs were first read on 30 December at 13:20 UTC, after the last version and before any B3LYP fit had finished. The B3LYP results with the full data were first read on 31 December at 05:36 UTC, when all of those fits had finished; no sparse-data fit had finished by then. The HF results with sparse data were first read on 31 December at 08:23 UTC, when all of those runs had finished and no B3LYP run with sparse data had. Each round of review was done by an AI assistant, with separate readers for spectroscopy, statistics, electronic structure, clarity
and an editor's or referee's view. No outside spectroscopist has reviewed the rules.

## Changes after results had been read

Everything here is later than the last version of the rules. None of it changed the rule, its six comparisons, the versions of separate predicates, the advice for each outcome, the 1 mÅ or σₓ.

| recorded | what changed | known at the time |
|---|---|---|
| 31 Dec 2026, 02:39 (67ecf80) | a curve over σₓ for both kinds of fit joins the refits (S5), after a review from outside the project; no verdict | the HF results with the full data |
| 31 Dec 2026, 03:09 (f9d2e23) | sparse data becomes the main question, with a new title (above); the sparse runs go before those of the molecules without a reference; single substitution with MP2 targets gets a line in Table 4, without a verdict | the same |
| 2 Jan 2027 | the paper is cut and filled out; one comparison joins; 20 runs are dropped (next section) | the HF and B3LYP results with the full data, and the HF results with sparse data |

## 2 January 2027: the paper cut and filled out

*Known then.* The HF results with the full data, read on 30 December; the B3LYP results with the full data and the HF results with sparse data, both read on 31 December. The B3LYP fits with sparse data were still running, and no result of theirs had been read.

*Added.*

- Fits with some bonds and angles held at computed values (S5, `held_hydrogen` and `held_angles`), because that is common practice. They carry no verdict. Their definition was written down before any of them had been made on a real run; only the numbers of molecules that can have them had been counted.
- Table 5, one molecule from start to finish. A rule picks it: the molecule whose difference between the hybrid and separate predicates is the median one in the main sparse comparison (HF, single substitution, class offsets). Those differences were known when the rule was written.
- Chart 1, a drawing of the test molecules; Figure 2, the mean bond error against the data set; Figure 3, the bond error of each molecule, which takes the place of most of the numbers by molecule in Secs. 4.1 and 4.2.

*A repair.* While the fits with held parameters were checked, two fits turned out to stop before their minimum: the refits of furan with single substitution and the shared-error weights, none of which had been
used in a table, and the separate predicates as run for dimethyl ether (S5). Since then every refit is brought to its minimum or refused (S4). On the 170 runs finished by then only furan's refits with the shared-error weights changed. The runs themselves were not touched.
The version of separate predicates held in symmetry, the main one by the rule of 29 and 30 December, was first computed for real runs after this repair. Its values for five molecules (HF, single substitution, class offsets) had been seen during the search for the cause; no average of it had. The repair was recorded before the averages were computed (D-530, fc1f66e). They were then read at 07:18 UTC (HF, single substitution) and 07:54 UTC (HF with the parent alone, HF and B3LYP with the full data), for every version in symmetry and the fits with held parameters, with both weightings.
For the parent alone the version with MP2's angles was missing, because those runs do not store the MP2 minimum again. It was added at about 08:00 UTC from the same molecule's single-substitution run, after the other results had been read and in the definition used there. Its result decides nothing under the rule (Table 4).
The look without furan and oxazole in Sec. 4.1 was taken after their errors had been seen.
After the results had been read, Sec. 3.9 was given the meaning of "loses" in brackets (adjusted interval above zero). The program that applies the rule had used that meaning since 30 December (`outcome` in `paper_controls.py`).

*Moved, not deleted.* To S5: the table of what follows from each outcome, the simulations behind "What to expect", old Table 5 (what the correlation test can tell apart) with its text, and details of the fits. To this part: what Secs. 3.6, 3.8 and 3.9 said about what was known when.
The main text now gives the warning that the scores of the test molecules were known once, in Sec. 3.6, and in one sentence of the abstract.

*Dropped.* Twenty runs: five molecules without an equilibrium reference (acetyl fluoride, fluoroacetylene, fluoroethane, formyl fluoride and isocyanic acid), at two levels, with class offsets and with MP2 targets. They could not have been scored against an equilibrium structure. None of the 20 had been run, so no result was left out; only the theory minima of the five had been computed.
The same molecules had been fitted with earlier versions of the program, when σₓ was set (above). The CCSD(T) minima of three of them, fluoroacetylene, formyl fluoride and isocyanic acid, stay as markers of cost (Sec. 3.11). Four further molecules, which are also in the offsets pool (chlorofluoromethane, ozone, vinyl fluoride and water), stay in S1.

*Renumbered.* Records older than this date use the numbers on the left.

| before | now |
|---|---|
| Sec. 2.5, the fits in brief | part of Sec. 3.7 |
| Sec. 4.4, what the prior and the constants each decide | part of Sec. 4.1 |
| Secs. 4.5 and 4.6, uncertainties and cost | Secs. 4.4 and 4.5 |
| Table 1, the fits in brief | Table 3 |
| Tables 2 and 3, errors before any fit, all and by kind of bond | Tables 1 and 2 |
| Table 5, what the correlation test can tell apart | Table S5.7 |
| – | Table 5, one molecule from start to finish |

This history was compiled from the project's log of about 500 dated decisions, which is in the repository. It names the choices and results that we know to bear on the comparisons of the paper; tests of the program that changed nothing are not listed.

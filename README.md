# Who Gets the Vaccine? Greedy and CELF When Diminishing Returns Break

**Presentation video:** https://youtu.be/4G481fkfPdg

This is my write-up of our team project for DCCS 309 Algorithms. The question is simple: if a hospital ward has only a few vaccine doses, who should get them? Greedy is the standard answer for problems like this, and CELF is the standard way to make greedy fast. Both are backed by a well-known theory. But that theory needs a property called diminishing returns, and vaccination does not have it. So we tested how well greedy and CELF still work when the theory does not cover them, on a real contact network from a hospital ward.

## TL;DR

- **Greedy matched the true optimum in every case we could check** (all 15 non-trivial cases with 2 or 3 doses), even though its usual 63% guarantee does not hold for this problem.
- **CELF was 5 to 8 times cheaper than greedy, but it is not safe here.** When the infection spreads easily, CELF picked different people and prevented about 8% fewer infections than greedy with 10 doses.
- **The people to vaccinate are nurses who connect patients.** Greedy never picked a patient.
- **A cheap rule, "longest total contact time" (weighted degree), came close to greedy with 10 doses.** Greedy's advantage was clearest with only 1 or 2 doses.
- **Vaccinating the "superspreaders" does not work.** With 10 doses in the high-spread setting, it prevented -1.01 infections, so slightly more people got sick.

## Contents

1. [The problem](#1-the-problem)
2. [Data: a hospital ward in Lyon](#2-data-a-hospital-ward-in-lyon)
3. [Infection model and objective](#3-infection-model-and-objective)
4. [Computing f(S) fast](#4-computing-fs-fast)
5. [Solutions we compared](#5-solutions-we-compared)
6. [The catch: no diminishing returns](#6-the-catch-no-diminishing-returns)
7. [Results](#7-results)
8. [Trade-offs](#8-trade-offs)
9. [What we expected and what we found](#9-what-we-expected-and-what-we-found)
10. [Limitations and next steps](#10-limitations-and-next-steps)
11. [How to reproduce](#11-how-to-reproduce)
12. [Repository structure](#12-repository-structure)
13. [References](#13-references)

## 1. The problem

Infections caught in hospitals are common. In acute-care hospitals, about 7 of every 100 patients in high-income countries and 15 of every 100 in low- and middle-income countries catch at least one infection during their stay [1]. Respiratory diseases like influenza spread through close contact between patients and staff. At the start of a pandemic there are not enough doses, so they must be prioritized, as with H1N1 in 2009 [2].

A natural idea is to vaccinate the people with the most contacts. The problem is that those people often meet the same people, so some doses are wasted on overlapping contacts. So our question was:

> Given only k doses, who in a ward should be vaccinated to prevent the most infections?

This is hard for two reasons. First, there are too many choices. Choosing 3 people out of 75 gives 67,525 sets, which is still fine, but choosing 10 gives about 829 billion. Second, even scoring one set is expensive, because the number of infections is random and has to be estimated by simulating many outbreaks.

## 2. Data: a hospital ward in Lyon

We used a public data set from SocioPatterns [3, 4]. In December 2010, 75 people in a hospital ward in Lyon, France, wore small sensors for about 4 days (97 hours). Every 20 seconds, the sensors recorded who was close to whom.

| Role | People |
|---|---|
| Nurses (NUR) | 27 |
| Doctors (MED) | 11 |
| Admin staff (ADM) | 8 |
| Patients (PAT) | 29 |

We made a weighted graph from it. Each person is a node, and two people share an edge if they were ever in contact, which gives 1,139 edges. The weight $w$ of an edge is the number of 20-second intervals the two people spent together, so $w = 90$ means 30 minutes in total.

One fact about this ward turned out to matter a lot: **patients almost never meet each other**. Only 13 of the 406 patient pairs were ever in contact, and patient-patient contact is only 0.6% of all contact time. Nurse-nurse contact is 39% and nurse-patient contact is 21%. So patients are connected mostly through nurses (402 nurse-patient edges). The original study also found that six nurses accounted for about 42% of all contacts with patients [3].

## 3. Infection model and objective

We used the **Independent Cascade** model [5]. When someone gets infected, they get one chance to infect each person they met. The longer two people were together, the higher the chance. If $\beta$ is the chance of passing the disease in one 20-second interval, then the chance over $w$ intervals is

$$p_{uv} = 1 - (1 - \beta)^{w_{uv}}$$

This is just "1 minus the chance that none of the $w$ intervals passes it". We could not use $\beta w$, because that goes above 1 for long contacts.

Other assumptions:

- **First case:** a random person who is not vaccinated.
- **Vaccine:** 100% effective. A vaccinated person can neither catch nor pass the disease, which is the same as removing them from the graph.
- **Three spread levels:** nobody knows the real $\beta$, so we chose three values by bisection, so that without any vaccine about 10%, 30% and 60% of the ward gets infected.

| Level | $\beta$ | Infected without vaccine | Expected infections without vaccine |
|---|---|---|---|
| low | 0.001028 | 10.1% | 7.6 |
| medium | 0.002052 | 30.2% | 22.7 |
| high | 0.005517 | 60.0% | 45.0 |

**Objective.** Let $S$ be the set of vaccinated people and $\sigma(S)$ the expected number of infected people when $S$ is vaccinated. We maximize

$$f(S) = \sigma(\emptyset) - \sigma(S)$$

over all sets with $|S| = k$. $f(S)$ is the expected number of infections prevented. Since $\sigma(\emptyset)$ is a constant, this is exactly the same as minimizing $\sigma(S)$. We wrote it as a maximization because the greedy theory in Section 6 is stated that way, and because "infections prevented" is easier to compare across methods (it is 0 with no vaccine).

## 4. Computing f(S) fast

Computing $\sigma(S)$ exactly is #P-hard for this model [9], and with 1,139 edges there are $2^{1139}$ ways the coins can fall. So we estimate it by simulation. Three ideas made this fast enough to run brute force on 67,525 sets.

1. **Flip all the coins in advance.** For every contact, we decide once whether it would pass the disease, with probability $p_{uv}$. One full set of coin flips is a "world" (Kempe et al. call this a live-edge graph [5]). In a world, a person gets infected exactly when they are connected to the first case through edges that pass the disease. Every method is scored on the same worlds, so differences come from the methods and not from luck in the simulation.
2. **Use component sizes.** After removing the vaccinated people, a world splits into connected groups. The first case lands in a group $c$ with probability $|c| / (n - |S|)$ and then infects all $|c|$ people in it, so the expected number of infections in one world is
   $$\frac{\sum_c |c|^2}{n - |S|}$$
   For example, if 8 unvaccinated people form groups of 5, 2 and 1, the expected number is $(25 + 4 + 1) / 8 = 3.75$.
3. **Solve all worlds at once.** We glue 1,000 worlds into one big graph with 75,000 nodes and call SciPy's `connected_components` once. This is in `simulate.py`.

We used **1,000 worlds for choosing people** and **10,000 new worlds for the final score**. This is like practicing on one set of problems and taking the exam on another, so no method can win by fitting the worlds it was chosen on.

## 5. Solutions we compared

| Method | How it chooses | Evaluations of $f$ for k = 10 | Type |
|---|---|---|---|
| Brute force | Try every set of k people | $\binom{75}{10} \approx 8.3 \times 10^{11}$ (we ran it only for k ≤ 3) | naive, exact |
| Random | k random people (average of 10 draws) | 0 | naive, fast |
| Degree | Met the most people | 0 | naive, fast |
| Weighted degree | Longest total contact time | 0 | naive, fast |
| Betweenness | On the most shortest paths between others (distance = 1/w) | 0 | naive, fast |
| Greedy | Add the person who prevents the most extra infections, k times | 705 | better |
| CELF | Lazy version of greedy with a max-heap | 84 to 143 | better, faster |
| Superspreader control | Vaccinate the people who would start the biggest outbreak | | baseline |

**Greedy.** Start with no one vaccinated. In round 1, try the vaccine on each of the 75 people and keep the best one. In round 2, keep that person and try each of the other 74, and so on. The extra infections one more person prevents is called the **marginal gain**:

$$\Delta(v \mid S) = f(S \cup \{v\}) - f(S)$$

With 10 doses this is $75 + 74 + \dots + 66 = 705$ evaluations. One run up to k = 10 also gives the answer for every smaller k.

**CELF** [7] keeps every person's last computed gain in a max-heap. In each round it recomputes only the person on top. If that person is still on top after the update, CELF picks them and skips everyone else. Leskovec et al. reported it can be up to 700 times faster than greedy.

**Superspreader control.** "Who would spread the disease the most?" is the influence maximization problem from Kempe et al. [5], and it is very well studied. We optimized it with CELF and vaccinated the people it picked, to see whether a good answer to that problem is also a good answer to ours.

Each evaluation of $f$ means scoring 1,000 worlds, so the **number of evaluations is the cost** we compare. Wall time is reported too, but it depends on how the evaluation is implemented (see Section 7.5).

## 6. The catch: no diminishing returns

### Why greedy and CELF are usually trusted

A function has **diminishing returns** (it is **submodular**) if one more person never helps more after we have already picked more people:

$$\Delta(v \mid A) \ge \Delta(v \mid B) \quad \text{whenever } A \subseteq B,\ v \notin B$$

If $f$ has diminishing returns and also never goes down when we add people (it is **monotone**), Nemhauser, Wolsey and Fisher proved that greedy always gets at least $1 - 1/e \approx 63\%$ of the optimum [6]. The idea of the proof is short. Let OPT be the best value with k people. The best k people together can close the remaining gap $\text{OPT} - f(S_i)$ (monotone). With diminishing returns, their separate gains add up to at least that gap, so one of them alone closes at least $1/k$ of it. Greedy picks the best person overall, so

$$\text{OPT} - f(S_{i+1}) \le \left(1 - \frac{1}{k}\right)\left(\text{OPT} - f(S_i)\right)$$

After k rounds, the gap is at most $(1 - 1/k)^k \, \text{OPT} \le \text{OPT}/e$. For k = 10 this gives at least 65%, and 63% for any k.

CELF depends on the same property. If gains only go down, an old gain is an upper bound on the current gain. So if the person on top is still on top after recomputing, nobody below can beat them, and CELF gives exactly the same answer as greedy.

The superspreader problem has diminishing returns [5]. In one world, the people infected are all the groups that contain a first case, so adding a first case can only add the groups not covered yet. This is a coverage problem, like the Set Cover greedy from class.

### Vaccination breaks it

Here is the example from our proposal, also shown in Figure 1. Patients s and t are both cared for by nurses a and b. To keep it simple, say every contact passes the disease and patient s is the first case.

![The 4-person counterexample](results/anim_counterexample.gif)

*Figure 1. The 4-person example: no vaccine, then nurse a vaccinated, then nurses a and b vaccinated. The second dose prevents more infections than the first.*

| Vaccinated | Infected | Prevented by this dose |
|---|---|---|
| nobody | 4 (all connected) | |
| nurse a | 3 (the disease goes around through b) | 1 |
| nurses a and b | 1 (s and t are cut off) | 2 |

So $\Delta(b \mid \emptyset) = 1$ but $\Delta(b \mid \{a\}) = 2$. **The second dose helped more than the first.** It is like two bridges over a river: closing one bridge does little, closing both does a lot.

This is not only because every contact passes the disease. With probability 0.5 per contact, listing all scenarios exactly gives $0.729 < 0.833$. With a random first case it also holds for every probability we tried from 1% to 100%. Our tests check the exact values (`test_core.py`).

**$f$ is not monotone either.** Because the first case is a random *unvaccinated* person, vaccinating someone outside the big group makes it more likely that the first case starts inside it. For example, if 8 of 10 people form one group and 2 are alone, the expected size is $(64 + 1 + 1)/10 = 6.6$. Vaccinate one of the loners and it becomes $(64 + 1)/9 = 7.2$. The vaccine made things worse.

**Is this just our first-case rule?** Partly. If the first case can be anyone, and a vaccinated first case infects no one, $f$ becomes monotone and the 4-person example gives 1.75 and 1.75, which is no longer a counterexample. But a ring of 6 (two patient pairs joined by nurse a on one side and nurse b on the other) still breaks diminishing returns under that rule: vaccinating a first raises the gain of b from 1.83 to 2.83. Our tests check this too.

### What this means

| | Needs diminishing returns? | What happens here |
|---|---|---|
| Greedy's 63% guarantee | Yes (and monotone) | Gone. Greedy has no guarantee at all |
| Greedy itself | No | Still runs, and it recomputes everyone every round |
| CELF's shortcut | Yes | Not safe. A person whose gain went up can stay buried in the heap |

So the theory tells us nothing about this problem, and we have to measure. This gives our two questions:

- **Q1.** Is greedy still close to the optimum?
- **Q2.** Does CELF still pick what greedy picks?

## 7. Results

All comparisons between methods use the 10,000 scoring worlds. Only the ratio to the optimum uses the 1,000 choosing worlds, because brute force is exactly optimal on those.

### 7.1 Q1: Greedy matched the optimum every time we could check

![Ratio to the optimum for k up to 3](results/fig_ratio.png)

*Figure 2. Each method's f(S) divided by the optimal f(S) from brute force, for 1 to 3 doses, on the choosing worlds. 1.00 means the method found the optimum.*

Figure 2 compares every method with the optimum.

- Greedy picked exactly the optimal set in all 9 cases of the main run (3 levels × k = 1, 2, 3).
- To make sure this was not luck, we reran k ≤ 2 with three other random seeds. Greedy was optimal again in all 18 cases.
- With one dose, greedy and brute force do the same search, so the meaningful cases are k = 2 and 3. **Greedy was optimal in all 15 of them.**
- Brute force for k = 3 took 5 to 12 minutes per level (320, 415 and 714 seconds). Greedy took 1.6 to 6.6 seconds to go all the way to k = 10.

The 63% bound is a worst-case promise, and here we did not even have that promise. In every case we could check, greedy got 100%. Kempe et al. [5] did not compare greedy with the optimum, so this is our own check. The honest limit is that we can only check up to 3 doses.

Why did greedy do so well without a guarantee? We think one reason is that the optimal sets for 1, 2 and 3 doses always came from the same four nurses (1115, 1193, 1210, 1295), so the best single person was always part of the best pair and the best triple.

### 7.2 Infections prevented by each method

![Infections prevented, k = 1 to 10](results/fig_averted.png)

*Figure 3. Expected infections prevented for 1 to 10 doses, on the 10,000 scoring worlds. Stars mark the brute-force optimum for k ≤ 3.*

Figure 3 shows how many infections each method prevents as the number of doses grows. Greedy (blue) is on top or tied at almost every point. The table gives the values with 10 doses.

| Infections prevented with 10 doses | low | medium | high |
|---|---|---|---|
| Greedy | **5.99** | **19.73** | **25.33** |
| CELF | 5.99 | 19.73 | 22.55 |
| Weighted degree | 5.99 | 19.73 | 25.22 |
| Degree | 5.77 | 18.64 | 22.01 |
| Betweenness | 5.78 | 18.55 | 21.72 |
| Random (10 draws) | 2.67 | 6.84 | 9.39 |
| Superspreader control | 3.47 | 1.12 | -1.01 |

- Ten doses (13% of the ward) chosen by greedy prevent 80%, 88% and 56% of the infections at the three levels. At high, about 20 people still get sick on average.
- Random never reached half of greedy.
- The only time a method scored above greedy on the scoring worlds was weighted degree at low with one dose (1.83 against 1.77). Nurses 1115 and 1210 are almost tied there, and the brute-force winner even switched between them depending on the seed.

Figure 4 shows one outbreak from the scoring worlds, with 5 doses at the medium level. It is the example closest to the averages, out of 640,000 (10,000 worlds × 64 possible first cases). It is only one example: over all 10,000 worlds, greedy prevents about 14 infections, degree about 11 and random about 3.

![The same outbreak with no vaccine, random, degree and greedy](results/anim_ward.gif)

*Figure 4. The same outbreak (same world, same first case, a nurse) with no vaccine and with 5 doses picked by random, degree and greedy. 23, 18, 11 and 8 people get infected.*

### 7.3 Q2: CELF is faster, but drifts away from greedy as spread grows

![Evaluations and seconds for k = 10](results/fig_cost.png)

*Figure 5. Evaluations of f and seconds for k = 10 (log scale). The label on each CELF bar is how many times cheaper it was than greedy.*

Figure 5 shows the cost. On the ward, CELF needed 5 to 8 times fewer evaluations than greedy. To check whether it still picks the same people, we ran this with 4 random seeds, so each seed has its own choosing and scoring worlds.

| | low | medium | high |
|---|---|---|---|
| Same set as greedy (4 seeds × k = 1 to 10) | 40 / 40 | 24 / 40 | 12 / 40 |
| Evaluations for k = 10 (greedy: 705) | 143 | 124 | 84 |
| Seconds for k = 10, CELF (greedy) | 0.3 (1.6) | 0.4 (2.7) | 1.0 (6.6) |
| f at k = 10, CELF divided by greedy | 1.00 | 1.00 | 0.89 to 0.98 (mean 0.92) |

At low spread, CELF picked exactly the same people as greedy every time, with about 5 times fewer evaluations. As the spread grows, CELF recomputes fewer people and also makes more mistakes. At medium it was up to about 5% worse for some middle budgets but caught up by k = 10. At high it ended **2% to 11% below greedy at k = 10, 8% on average**.

Why only 5 to 8 times faster, and not 700? In round 1, CELF still has to compute all n gains. After that, it needs at least one evaluation per round. So its minimum is $n + k - 1$ evaluations against greedy's roughly $kn$, and the speedup can never be much more than k. With 10 doses, about 10 times is the ceiling. The 700 times in the CELF paper comes from problems where many more items are picked.

### 7.4 Why CELF goes wrong

To see what happens inside CELF, we traced it round by round on the same worlds and also computed every person's true gain in every round, which is what greedy looks at.

![CELF round by round](results/fig_celf_trace.png)

*Figure 6. CELF round by round, for 10 doses. Blue: true gain of the best available person (greedy's pick). Orange: gain of the person CELF picked. Open circles: the old gain CELF had stored for the best person. Gray bands: rounds where CELF missed the best person.*

| | low | medium | high |
|---|---|---|---|
| Recomputed gains that went **up** | 0 of 68 | 4 of 49 | 9 of 9 |
| Rounds where CELF missed the best person | 0 of 10 | 3 of 10 | 7 of 10 |

Figure 6 and the table show the difference between the levels.

- At **low**, every recomputed gain went down. The objective behaved as if it had diminishing returns, so CELF matched greedy in every round.
- At **high**, every recomputed gain went up. So from round 2 on, CELF recomputed the person on top, saw that their gain had grown past everyone else's old gain, and took them right away. That is why it used the minimum, $84 = 75 + 9$ evaluations. Meanwhile, from round 5 on (right panel of Figure 6), the best person was always nurse 1210, whose true gain grew from 2.54 to 3.52. CELF still trusted the old value 1.63 from round 1 and never looked at this nurse again.

So the cheapest CELF run was also the most wrong one. This is the logic behind it: an old gain that is too low hides a good person, and a recomputed gain that goes up makes CELF stop early, so it never finds out.

Our explanation for why gains go up at high spread is the two-nurse situation from Section 6. When the infection spreads easily, the ward is one big group with many paths, so one vaccine alone does little because the disease goes around. After some nurses are vaccinated, the nurses who still connect groups become much more important. This is our interpretation of the trace, not something we proved.

### 7.5 A bigger network: CELF is exact when the theory holds

We also ran both algorithms on the SNAP email-Eu-core network [8], only to measure speed. It lists 1,005 people, but 19 of them have no edge to anyone else, so our graph has 986 people and 16,064 edges, all with weight 1. We used the 30% level and 100 worlds.

| | Greedy | CELF |
|---|---|---|
| Vaccination: evaluations for k = 10 | 9,815 | 996 (10x fewer) |
| Vaccination: seconds | 92 | 8 (11x faster) |
| Vaccination: same set as greedy | | 3 of 10 budgets, at most 2.1% worse, equal at k = 10 (42.31) |
| Superspreader problem: same set as greedy | | **10 of 10 budgets** |

This is the clearest picture of the theory. On the superspreader problem, which has diminishing returns, CELF was exact every time. On vaccination, which does not, it was only close.

One note on fairness: for the superspreader problem, greedy also used 9,815 evaluations but took only 0.2 seconds, because that objective reuses component labels computed once. That is why we compare the two problems by evaluations, not by seconds.

### 7.6 Vaccinating superspreaders does not work

![Roles of the 10 people each method chose](results/fig_roles.png)

*Figure 7. Roles of the 10 people each method picked with 10 doses. The whole ward has 27 NUR, 11 MED, 8 ADM and 29 PAT.*

With 10 doses, the superspreader picks prevented 3.47, 1.12 and **-1.01** infections at the three levels (greedy: 5.99, 19.73, 25.33). At high, $f$ was negative for every k from 6 to 10 (the green line in Figure 3).

The reason follows from the two sections above. The first superspreader already sits in the big group, so any later pick only adds spread in worlds where it starts somewhere else. That makes the next picks isolated people on the edge of the ward, mostly patients (6 of 10 at high, Figure 7). Vaccinating them hardly blocks anything, and since the first case is chosen among unvaccinated people, removing them makes it more likely that the outbreak starts in the big group, which is the non-monotone effect from Section 6.

The negative value is not a bug. If the first case were chosen from all 75 people, every set of size k would be scaled by the same factor $(75 - k)/75$, so the values would change but the ranking of methods and the sets chosen would not.

**"Who spreads the most" and "who should be blocked" are different questions.**

### 7.7 Who gets the vaccine: nurses

- Brute force picked only nurses for k ≤ 3, at all three levels.
- Greedy's 10 picks were 7 nurses and 3 doctors at low and medium, and 8 nurses, 1 doctor and 1 admin at high. **Never a patient** (Figure 7).
- This fits the data in Section 2. Patients rarely meet each other, and one nurse meets about 15 of the 29 patients, so the paths between patients go through nurses. Vaccinating a nurse cuts many of those paths at once.

### 7.8 Simple rules

- **Weighted degree was the strongest simple rule.** At low and medium with 10 doses, the 10 people with the longest total contact time were exactly greedy's 10. At high it was 25.22 against 25.33. This makes sense in our model, because a longer contact means a higher chance of passing the disease, so the people with the most contact time are the main paths.
- **Greedy's lead is biggest with few doses:** 3.12 against 2.58 at medium with one dose, 6.05 against 5.41 with two, and 4.87 against 4.14 at high with two. Weighted degree ranks people one by one and cannot see that two nurses might cover the same patients. Greedy can, because it recomputes the gain after each pick.
- **Degree was weak at low spread.** With one dose at low, it reached only 35% of the optimum (Figure 2), because it picked an admin staff member (1098) who met many people but only briefly. Short contacts rarely pass the disease at low spread. At high spread short contacts matter more, and degree reached 82% to 94% of the optimum.

## 8. Trade-offs

| Method | Quality on our ward | Cost for k = 10 | Guarantee here | When I would use it |
|---|---|---|---|---|
| Brute force | Exact (on the choosing worlds) | ~8.3 × 10¹¹ evaluations, so only k ≤ 3 | Exact | Small k, or to check other methods |
| Greedy | Optimal in all 15 checks, never clearly beaten | 705 evaluations, 2 to 7 s | None | The default for this problem |
| CELF | Same as greedy at low spread, up to 11% worse at high | 84 to 143 evaluations, under 1 s | None (exact only with diminishing returns) | Very large networks, and only after checking it against greedy |
| Weighted degree | Same as greedy with 10 doses at low and medium, behind with 1 or 2 doses | No simulation | None | When no simulation is possible and there are many doses |
| Degree | 35% of optimum at low, k = 1 | No simulation | None | Not recommended |
| Superspreader control | Negative at high, k = 10 | CELF on another objective | Exact theory for the wrong objective | Not for vaccination |

A few trade-offs stood out.

- **Speed against correctness.** CELF saves time by trusting old gains. That trust is exactly what diminishing returns gives, so CELF's saving and its risk come from the same place. On our ward, greedy takes only seconds, so the saving is not worth the risk. On a network with millions of people it could be, but then I would at least check CELF against greedy on small budgets.
- **Simulation against a simple rule.** Weighted degree needs only contact times, which a hospital might estimate from shift and patient assignment tables. Greedy needs a model and a $\beta$, which nobody knows exactly. With many doses the simple rule was almost as good. With few doses, which is exactly when doses are precious, greedy was clearly better.
- **Average against risk.** Our objective is the average number of infections prevented, so greedy optimizes the average. Two sets with the same average could still differ in how often a really large outbreak happens. If a hospital cares more about avoiding the worst case, the objective should change (for example, the chance of an outbreak over half the ward), and greedy can be run on that objective in the same way.

## 9. What we expected and what we found

| In our proposal we expected | What we found |
|---|---|
| Greedy beats the simple rules and gets well above 63% of the optimum | Greedy was optimal in every case we checked. But weighted degree came within 1% at 10 doses |
| CELF is much faster and picks the same or nearly the same people | 5 to 8 times fewer evaluations. Same people at low spread, about 8% fewer infections prevented at high spread |
| Degree falls behind as k grows | The opposite at low and medium: degree was weakest with few doses and caught up as k grew. It only fell further behind in absolute numbers at high |
| (Open question) Vaccinating superspreaders protects the ward | No. At high spread it made things slightly worse |

## 10. Limitations and next steps

- **One ward, four days.** Different staff and patients would change who is picked, though I expect "nurses who connect patients" to hold in similar wards.
- **Time is ignored.** We merged four days of contacts into one static graph, so some infection paths are impossible in time order. A temporal network is the first thing I would add.
- **Perfect vaccine.** Real flu vaccines are far from 100% effective. Partial protection could be modeled by lowering a person's transmission probability instead of removing them.
- **Optimality only up to 3 doses.** For larger k we can only compare with the simple rules.
- **The objective is an average.** We did not optimize or report the risk of very large outbreaks.
- **The email network test is a speed test only.** All weights are 1, and we used only 100 worlds and one spread level.
- **A safer CELF.** If a recomputed gain goes up, that is a sign the old values cannot be trusted, so CELF could recompute everyone in that round. We did not implement it, and at high spread it would probably fall back to almost plain greedy.

## 11. How to reproduce

Python 3.11 with numpy, scipy, networkx and matplotlib (pytest for the tests).

```bash
pip install -r requirements.txt
python -m pytest -q                       # 13 tests, no data needed

# download the two data files first (see data/README.md)
python run_experiments.py --data data/hospital_lyon_contacts.dat.gz   # main run, about 26 min (mostly brute force k = 3)
python run_scalability.py --data data/email-Eu-core.txt.gz            # about 2 min
python run_celf_trace.py --data data/hospital_lyon_contacts.dat.gz    # about 30 s
python make_plots.py                                                   # the 5 figures in results/
python make_animation.py --data data/hospital_lyon_contacts.dat.gz    # the 2 GIFs (about 10 min)

# seed checks
python run_experiments.py --data data/hospital_lyon_contacts.dat.gz --seed 10 --kmax 2 --brute-kmax 2 --out results/seed_check/seed10.csv
python run_experiments.py --data data/hospital_lyon_contacts.dat.gz --seed 10 --brute-kmax 0 --out results/seed_check/k10_seed10.csv
```

Times are from a laptop with an Intel Core Ultra 7 258V. Defaults: 1,000 worlds for choosing (seed 1), 10,000 worlds for scoring (seed 2), k = 1 to 10, brute force for k ≤ 3, random averaged over 10 draws.

The tests check the exact values of the 4-person and 6-person examples, the infection count on a small path, that greedy equals brute force for one dose and never beats it, that CELF equals greedy when diminishing returns hold (the superspreader objective), a case where CELF misses the best person, the two file loaders, and the animation helpers.

## 12. Repository structure

```
.
├── README.md               this write-up
├── requirements.txt
├── data/README.md          where to download the two data sets
├── data.py                 load the ward and SNAP files as weighted graphs, small test graphs
├── simulate.py             live-edge worlds, sigma(S), f(S), superspreader spread, beta calibration
├── algorithms.py           brute force, greedy, CELF, random, degree, weighted degree, betweenness
├── run_experiments.py      main ward experiment, writes results/results.csv
├── run_scalability.py      greedy vs CELF on email-Eu-core, writes results/scalability.csv
├── run_celf_trace.py       CELF round by round, writes results/celf_trace.csv
├── make_plots.py           the 5 figures, writes results/fig_*.png
├── make_animation.py       the 2 animations, writes results/anim_*.gif
├── test_core.py            13 tests
└── results/
    ├── results.csv, scalability.csv, celf_trace.csv, *.log
    ├── fig_*.png, anim_*.gif
    └── seed_check/         reruns with seeds 10, 20 and 30
```

## 13. References

[1] World Health Organization, "WHO launches first ever global report on infection prevention and control," news release, 6 May 2022. https://www.who.int/news/item/06-05-2022-who-launches-first-ever-global-report-on-infection-prevention-and-control

[2] CDC, "Use of influenza A (H1N1) 2009 monovalent vaccine: recommendations of the Advisory Committee on Immunization Practices (ACIP)," *MMWR Recommendations and Reports*, 58(RR-10), 2009.

[3] P. Vanhems et al., "Estimating potential infection transmission routes in hospital wards using wearable proximity sensors," *PLOS ONE*, 8(9): e73970, 2013. https://doi.org/10.1371/journal.pone.0073970

[4] SocioPatterns, Hospital ward dynamic contact network. http://www.sociopatterns.org/datasets/hospital-ward-dynamic-contact-network/

[5] D. Kempe, J. Kleinberg, and É. Tardos, "Maximizing the spread of influence through a social network," in *Proc. KDD*, 2003. https://doi.org/10.1145/956750.956769

[6] G. L. Nemhauser, L. A. Wolsey, and M. L. Fisher, "An analysis of approximations for maximizing submodular set functions I," *Mathematical Programming*, 14: 265-294, 1978. https://doi.org/10.1007/BF01588971

[7] J. Leskovec, A. Krause, C. Guestrin, C. Faloutsos, J. VanBriesen, and N. Glance, "Cost-effective outbreak detection in networks," in *Proc. KDD*, 2007. https://doi.org/10.1145/1281192.1281239

[8] SNAP, email-Eu-core network. https://snap.stanford.edu/data/email-Eu-core.html

[9] W. Chen, C. Wang, and Y. Wang, "Scalable influence maximization for prevalent viral marketing in large-scale social networks," in *Proc. KDD*, 2010. https://doi.org/10.1145/1835804.1835934

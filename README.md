# Which Sphere should I join next?

**Dahype AI/ML internship task · Krishna Keshav · IIT Kharagpur**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/124-CE/dahype-sphere-recommender/blob/main/Dahype_Sphere_Recommendations.ipynb) &nbsp; [Read the executed notebook](Dahype_Sphere_Recommendations.ipynb) · [Held-out results](#held-out-results) · [Reproduce the run](#reproduce-the-run)

I built a top-ten community recommender using MovieLens as a proxy for Dahype. My main question was how to help people discover relevant Spheres without filling the list with near-duplicates.

The selected policy improved **NDCG@10 by 77% over popularity** on held-out interactions. The strongest lesson came from a failure. None of the 761 items without earlier members entered a single EASE shortlist. Reordering the shortlist could never give those items exposure.

## Task 1 · What Twitter taught me about retrieval

Twitter’s 2023 release separates the work of finding candidates from deciding their final order. Home Mixer brings together posts from the follow network and outside it. Graph interactions and interest representations such as SimClusters help surface unfamiliar content. Ranking uses richer features, and the final list accounts for visibility, repetition and author diversity. This made me ask where a brand-new Sphere could enter my own pipeline. I checked the top 100 candidates as well as the final ten to find out.

[Twitter’s algorithm](https://github.com/twitter/the-algorithm) · [Home Mixer](https://github.com/twitter/the-algorithm/blob/main/home-mixer/README.md) · [SimClusters](https://github.com/twitter/the-algorithm/blob/main/src/scala/com/twitter/simclusters_v2/README.md)

## Task 2 · From ratings to memberships

I treated each movie as a Sphere and every rating as a join, irrespective of stars. An unobserved pair is unknown. The [MovieLens latest-small](https://grouplens.org/datasets/movielens/latest/) snapshot has 100,836 interactions from 610 users across a catalog of 9,742 movies.

| History available | Scoring rule | Reason |
|---|---|---|
| No joins | Popularity, with optional interest input | Provide useful suggestions before there is a behavioural signal |
| One timestamp group | 80% standardised log popularity + 20% standardised genre affinity | Personalise gradually from sparse evidence |
| Two or more groups | EASE with λ = 200 | Learn directional relationships between memberships |

The switch after one group is a design assumption. I would validate it on real signup cohorts. The main test set covers **established users**. I evaluated first visits separately.

For each request I exclude already joined and inaccessible Spheres, take up to 100 eligible candidates, and scale their relevance to [0, 1]. The system can add a permission-aware friendship boost. For established users, a greedy variant of maximal marginal relevance (MMR) selects ten suggestions. After every pick, it subtracts 0.10 times the greatest genre similarity to any previous pick.

**An example from the notebook.** For user 16, *The Godfather Part II* came first. *City of God* and *Forrest Gump* were almost tied. The latter overlapped less with the first film and moved from third to second. The two held-out hits moved from ranks 3 and 9 to 2 and 7. Recall stayed at 2/9 while NDCG rose from 0.1883 to 0.2266. This illustrates the mechanism. Across all users, the reranker slightly reduced NDCG.

## Held-out results

![Held-out ranking and diversity comparison for 610 users](results.png)

| Method | Recall@10 | NDCG@10 | Catalog coverage | Within-list diversity |
|---|---:|---:|---:|---:|
| Popularity | 0.03671 | 0.04501 | 1.15% | 0.70241 |
| Item cosine | 0.05625 | 0.05433 | 4.93% | 0.64681 |
| Tuned EASE | 0.08019 | 0.08020 | 6.51% | 0.69777 |
| 50% EASE + 50% genre | 0.07902 | **0.08059** | **6.90%** | 0.64069 |
| **Selected EASE + MMR** | **0.08105** | 0.07970 | 6.43% | **0.71047** |

I chose the policy before evaluating the test set. The equal blend led on NDCG and coverage. EASE + MMR led on recall and variety. **217 of 610** users received at least one hit, leaving 393 with none. These are offline matches, with no claim of live engagement lift.

### Evaluation protocol

- **Time split.** Keep each user's tied timestamps together. Reserve the last two blocks for validation and test, each roughly 10% of distinct timestamps. The split gives 82,397 training, 9,349 validation and 9,090 test joins. A common 80% time cutoff would leave just 28 users active on both sides.
- **Selection.** Rank all unjoined catalog items. Average recall and binary NDCG over users, including cold targets. Use validation NDCG@10 for tuning, then recall for ties. Compare the diversity penalty separately. Refit on the 91,746 earlier joins before test evaluation.
- **Limits.** This measures history completion. Ratings can be logged in batches, other users may contribute later calendar activity, and the catalog is assumed known. Genre cosine is both the diversity penalty and the basis of the diversity metric. Satisfaction needs its own measurement.

## Research questions and decisions

| Question | Experiment | Validation evidence |
|---|---|---|
| Does personalisation help? | Compare popularity with item cosine and genre profiles | NDCG@10 was 0.05555, 0.07310 and 0.01097 respectively. Membership overlap was informative. |
| How confident should a join make us? | Six implicit ALS configurations varying dimension, confidence and regularisation | Reducing α from 20 to 2 raised NDCG from 0.06255 to 0.06968 at 32 factors and λ = 1. |
| Does optimising pairs improve the first ten? | Five BPR runs using uniform negative sampling | 20 epochs led at 0.06375. Pairwise loss kept falling through 40 epochs while validation NDCG slipped. |
| Can linear item weights improve on cosine? | Nine EASE penalties from 1 to 1,000 with a zero diagonal | λ = 200 led at 0.08339. A smaller user-side solve gave the same predictions as the direct formula in a toy check. |
| Do models add complementary information? | Twelve weighted blends after standardising unseen scores per user | Equal EASE and genre weights led at 0.08437. Genre features helped in combination despite weak standalone performance. |
| How stable is the lead? | 5,000 paired bootstrap resamples of user-level NDCG differences | Mean gain +0.000986. The middle 95% ranged from −0.002735 to +0.004625. The lead was uncertain. This check omits retraining and model-selection uncertainty. |
| What does variety cost? | Five MMR penalties from 0 to 0.40 | At β = 0.10, diversity rose from 0.69294 to 0.70736 while NDCG moved from 0.08339 to 0.08326. |

### Three product questions

**What does a new user see?** In five user folds I excluded the held-out group from popularity counts. Popularity reached 0.09279 NDCG for first visits. On the separate second-visit target, adding a genre profile from first joins raised NDCG from 0.05644 to 0.09170. Real onboarding preferences were unavailable.

**Who discovers a Sphere with zero members?** I estimated a cold item vector by averaging warm ALS vectors by genre, then averaging the means for the new item's tags. Giving this method two slots matched 9 of 700 cold validation joins, with 6.18 expected under random tie-breaking. Overall validation NDCG fell to 0.07325. The frozen main list missed all 788 cold test joins. I would trial a separate discovery section and measure exposure, joins and later participation. The notebook also estimates the cost of reserving one slot for 10% of users on validation only.

**How should friends influence ranking?** Add `0.10 × visible friends in Sphere / (eligible friends + 5)` to shortlist relevance before reranking. The denominator smooths small friend groups. The synthetic example shows Robotics passing Python when two permitted friends join. Hidden memberships, blocked relationships and inaccessible Spheres cannot contribute. MovieLens has no friendship graph, so this is a design demonstration.

### Moving to production

At a million Spheres, a single dense float32 item matrix would take about 4 TB. I would benchmark sparse implicit ALS with approximate nearest-neighbour retrieval, add topic and social candidate sources, then measure shortlist recall and latency. An online experiment should track joining and subsequent participation alongside hides, exits and small-community exposure.

## Reproduce the run

1. [Open the notebook in Colab](https://colab.research.google.com/github/124-CE/dahype-sphere-recommender/blob/main/Dahype_Sphere_Recommendations.ipynb) and choose **Runtime → Run all** on CPU. Saved outputs are also available in the [GitHub notebook](Dahype_Sphere_Recommendations.ipynb).
2. The notebook downloads and checks the September 2018 [GroupLens archive](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip). If necessary, upload that archive to the runtime as `ml.zip`. The dataset is excluded from this repository. [Terms and data dictionary](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html).
3. For local Jupyter, install the [tested package versions](requirements.txt) in a Python 3.12 environment and open the notebook. Use the worked example in section 10 to inspect a recommendation and the follow-up in section 11 to examine cold exposure.

**Methods** · [Implicit ALS](https://doi.org/10.1109/ICDM.2008.22) · [Bayesian Personalised Ranking](https://arxiv.org/abs/1205.2618) · [EASE](https://arxiv.org/abs/1905.03375) · [MMR](https://doi.org/10.1145/290941.291025)

I used ChatGPT to help implement experiments, check calculations and organise the analysis.

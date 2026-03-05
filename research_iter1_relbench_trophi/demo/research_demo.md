# RelBench+Trophic

## Summary

Comprehensive catalog of all 11 RelBench database schemas with directed FK edge lists extracted from source code, published GNN-vs-baseline performance data across 40+ tasks from 4 papers, and a methodology guide for computing trophic coherence q on small schema graphs including edge cases. Includes preliminary q computations for all 11 databases ranging from q=0 (perfectly coherent simple stars and hierarchies) to q=0.468 (complex multi-path schemas like rel-ratebeer). Initial correlation analysis is INCONCLUSIVE: no clear monotonic relationship between schema trophic coherence and GNN advantage, suggesting the hypothesis needs refinement.

## Research Findings

## Part A: Complete Schema Catalog for All 11 RelBench Databases

All schemas were extracted from the official RelBench source code on GitHub [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], with cross-referencing against the RelBench v1 paper [12] and v2 paper [14]. The direction convention used throughout is FK-to-PK: an edge goes FROM the table containing the foreign key TO the table containing the primary key. This matches the prey-to-predator convention in food web ecology (detail-to-master = energy source-to-consumer).

### V1 Databases (7 databases)

**rel-amazon** (3 tables, 2 FK edges) [1]: Tables: product, customer, review. FK edges: review->customer (via customer_id), review->product (via product_id). Simple star topology with review as the sole basal node (in-degree 0). Product and customer are sink nodes (out-degree 0).

**rel-hm** (3 tables, 2 FK edges) [4]: Tables: article, customer, transactions. FK edges: transactions->customer (via customer_id), transactions->article (via article_id). Identical star topology to rel-amazon with transactions as basal node.

**rel-event** (5 tables, 7 FK edges across 6 unique directed pairs) [5]: Tables: users, events, event_attendees, event_interest, user_friends. FK edges: events->users, event_attendees->events, event_attendees->users, event_interest->events, event_interest->users, user_friends->users (via user col), user_friends->users (via friend col). The user_friends table has two FK columns both referencing users, creating parallel edges in the schema graph. Users is the universal sink receiving edges from all other tables. Basal nodes: event_attendees, event_interest, user_friends.

**rel-f1** (9 tables, 13 FK edges) [2]: Tables: circuits, constructors, drivers, races, results, standings, constructor_results, constructor_standings, qualifying. FK edges: races->circuits; results->races, results->drivers, results->constructors; standings->races, standings->drivers; constructor_results->races, constructor_results->constructors; constructor_standings->races, constructor_standings->constructors; qualifying->races, qualifying->drivers, qualifying->constructors. CRITICAL FINDING: Despite having 9 tables and 13 edges, this is a PERFECTLY HIERARCHICAL 3-level schema. Level 1 (basal): results, standings, constructor_results, constructor_standings, qualifying. Level 2: races, drivers, constructors. Level 3 (sink): circuits. Every single edge connects nodes exactly one level apart, making this schema have perfect trophic coherence (q=0) despite its apparent complexity.

**rel-stack** (7 tables, 11 FK edges including 1 self-loop) [3]: Tables: users, posts, comments, badges, postLinks, postHistory, votes. FK edges: posts->users (OwnerUserId), posts->posts (ParentId, SELF-LOOP), comments->users, comments->posts, badges->users, postLinks->posts (PostId), postLinks->posts (RelatedPostId), postHistory->posts, postHistory->users, votes->posts, votes->users. UNIQUE FEATURE: The posts->posts self-loop via ParentId represents Q&A parent-child relationships and is the ONLY self-loop across all 11 RelBench databases. PostLinks also creates parallel edges to posts. The RelGNN paper specifically identifies this self-loop as a challenge for standard heterogeneous GNNs [13]. Basal nodes: comments, badges, postLinks, postHistory, votes.

**rel-avito** (8 tables, 11 FK edges) [6]: Tables: UserInfo, AdsInfo, Location, Category, SearchInfo, PhoneRequestsStream, SearchStream, VisitStream. FK edges: AdsInfo->Location, AdsInfo->Category, SearchInfo->UserInfo, SearchInfo->Location, SearchInfo->Category, PhoneRequestsStream->UserInfo, PhoneRequestsStream->AdsInfo, SearchStream->SearchInfo, SearchStream->AdsInfo, VisitStream->UserInfo, VisitStream->AdsInfo. Three stream tables (basal) feed into intermediate tables (AdsInfo, SearchInfo) which reference dimension tables (UserInfo, Location, Category). Multi-path topology with 3 depth levels.

**rel-trial** (15 tables, 15 FK edges) [7]: The largest v1 schema. Tables: studies, outcomes, outcome_analyses, drop_withdrawals, reported_event_totals, designs, eligibilities, interventions, conditions, facilities, sponsors, interventions_studies, conditions_studies, sponsors_studies, facilities_studies. FK edges: outcomes->studies, outcome_analyses->studies, outcome_analyses->outcomes, drop_withdrawals->studies, reported_event_totals->studies, designs->studies, eligibilities->studies, interventions_studies->studies, interventions_studies->interventions, conditions_studies->studies, conditions_studies->conditions, sponsors_studies->studies, sponsors_studies->sponsors, facilities_studies->studies, facilities_studies->facilities. Near-star topology centered on studies. The outcome_analyses table creates the key shortcut: it FKs to both outcomes AND directly to studies, while outcomes also FKs to studies. Nine basal nodes (all the detail/junction tables with in-degree 0).

### V2 Databases (4 databases)

**rel-arxiv** (6 tables, 6 FK edges across 5 unique pairs) [10]: Tables: papers, categories, citations, paperCategories, authors, paperAuthors. FK edges: citations->papers (Paper_ID), citations->papers (References_Paper_ID), paperCategories->papers, paperCategories->categories, paperAuthors->papers, paperAuthors->authors. The citations table has parallel edges to papers (two FK columns), representing paper-cites-paper relationships. Star centered on papers. Basal: citations, paperCategories, paperAuthors.

**rel-salt** (4 tables, 6 FK edges across 3 unique pairs) [9]: Tables: salesdocumentitem, salesdocument, customer, address. FK edges: salesdocumentitem->salesdocument (SALESDOCUMENT), salesdocumentitem->customer (SOLDTOPARTY), salesdocumentitem->customer (SHIPTOPARTY), salesdocumentitem->customer (BILLTOPARTY), salesdocumentitem->customer (PAYERPARTY), customer->address (ADDRESSID). Simplest v2 schema. Four parallel FK columns from salesdocumentitem to customer represent distinct party roles. Chain-with-branch topology.

**rel-ratebeer** (13 tables, 21 FK edges) [8]: The most complex schema across all 11 databases. Tables: beers, brewers, beer_styles, countries, users, beer_ratings, availability, beer_upcs, favorites, places, place_ratings, place_types, states. FK edges: beers->brewers, beers->beer_styles, brewers->countries, brewers->states, brewers->place_types, beer_ratings->users, beer_ratings->beers, beer_ratings->availability, availability->beers, availability->places, availability->countries, availability->users, beer_upcs->beers, favorites->users, favorites->beers, places->states, places->place_types, places->countries, place_ratings->places, place_ratings->users, states->countries. Multiple alternative paths create 5 effective depth levels (e.g., beer_ratings->beers directly vs beer_ratings->availability->beers). Basal: beer_ratings, beer_upcs, favorites, place_ratings.

**rel-mimic** (6 tables, 11 FK edges) [11]: Tables: patients, admissions, icustays, procedureevents, d_items, chartevents. FK edges: admissions->patients, icustays->admissions, icustays->patients, procedureevents->admissions, procedureevents->d_items, procedureevents->icustays, procedureevents->patients, chartevents->admissions, chartevents->d_items, chartevents->icustays, chartevents->patients. Hierarchical chain with extensive shortcuts: procedureevents and chartevents each directly FK to patients, admissions, icustays, AND d_items (4 FKs each), despite the chain icustays->admissions->patients existing. This creates high trophic incoherence. Basal: procedureevents, chartevents.

## Part B: Published GNN-vs-Baseline Performance Results

### V1 Entity Classification (AUROC, higher is better)

The Rel-LLM paper [15] provides exact reproductions of RelBench v1 baselines comparing LightGBM against RDL (heterogeneous GNN):

- **rel-amazon**: user-churn LightGBM 52.22 vs RDL 70.42 (gap +18.2), item-churn 62.54 vs 82.81 (gap +20.3) [15]
- **rel-hm**: user-churn 55.21 vs 69.88 (gap +14.7) [15]
- **rel-f1**: driver-dnf 68.85 vs 72.62 (gap +3.8), driver-top3 73.93 vs 75.54 (gap +1.6) [15]
- **rel-stack**: user-engagement 63.39 vs 90.59 (gap +27.2), user-badge 63.43 vs 88.86 (gap +25.4) [15]
- **rel-trial**: study-outcome 70.09 vs 68.60 (gap -1.5, LightGBM wins!) [15]
- **rel-event**: user-repeat 68.04 vs 76.89 (gap +8.9), user-ignore 79.93 vs 81.62 (gap +1.7) [15]
- **rel-avito**: user-visits 53.05 vs 66.20 (gap +13.2), user-clicks 53.60 vs 65.90 (gap +12.3) [15]

The average classification AUROC gap across all tasks is +12.14 points in favor of GNN [15].

### V1 Entity Regression (MAE, lower is better)

From the same source [15]:
- **rel-amazon**: user-ltv LightGBM 16.783 vs RDL 14.313 (14.7% improvement), item-ltv 60.569 vs 50.053 (17.4%) [15]
- **rel-hm**: item-sales 0.076 vs 0.056 (26.3% improvement) [15]
- **rel-f1**: driver-position 4.170 vs 4.022 (3.5%) [15]
- **rel-stack**: post-votes 0.068 vs 0.065 (4.4%) [15]
- **rel-trial**: study-adverse 44.011 vs 44.473 (-1.0%, LightGBM better), site-success 0.425 vs 0.400 (5.9%) [15]
- **rel-event**: user-attendance 0.264 vs 0.258 (2.3%) [15]
- **rel-avito**: ad-ctr 0.041 vs 0.041 (0.0%) [15]

### V2 Results

From the RelBench v2 paper [14], GNN advantages are often dramatic on new task types:

**Autocomplete Binary Classification (AUROC)**: rel-avito searchinfo-isuserloggedon LightGBM 59.09 vs GNN 82.57 (+23.5); rel-trial eligibilities-adult 58.10 vs 94.91 (+36.8); rel-trial eligibilities-child 59.78 vs 87.25 (+27.5); rel-trial studies-has_dmc 76.47 vs 78.21 (+1.7); rel-event event_interest-interested 51.25 vs 54.16 (+2.9); rel-event event_interest-not_interested 52.88 vs 60.40 (+7.5) [14]. One negative result: rel-avito searchstream-click 68.33 vs 55.92 (-12.4) [14].

**Autocomplete Multiclass (Accuracy%)**: rel-salt item-plant LightGBM 60.97 vs GNN 99.70 (+38.7); rel-salt item-shippoint 4.72 vs 98.54 (+93.8); rel-stack badges-class 1.93 vs 79.97 (+78.0) [14].

**Autocomplete Regression (R-squared)**: rel-hm transactions-price LightGBM -0.160 vs GNN 0.736 (+0.90); rel-ratebeer beer_ratings-total_score -0.014 vs 0.394 (+0.41); rel-f1 results-position -2.437 vs 0.394 (+2.83) [14].

**Entity Classification (v2 databases)**: rel-arxiv paper-citation LightGBM 71.21 vs GNN 82.50 (+11.3 AUROC); rel-ratebeer user-churn 83.92 vs 94.27 (+10.4); rel-ratebeer beer-churn 76.21 vs 78.67 (+2.5); rel-arxiv author-category (multiclass) 2.01% vs 50.74% (+48.7) [14].

**Entity Regression (v2)**: rel-arxiv author-publication R-sq LightGBM -0.210 vs GNN 0.249 (+0.46); rel-hm item-sales -0.017 vs 0.215 (+0.23); rel-ratebeer user-count -0.170 vs 0.625 (+0.80) [14].

**Recommendation (MAP)**: rel-arxiv paper-cocitation LightGBM 11.01 vs ID-GNN(4) 35.39 (+24.4); rel-f1 driver-circuit LightGBM 57.77 vs ID-GNN(4) 76.18 (+18.4) [14].

### RelGNN Results

The RelGNN paper [13] reports that RelGNN surpasses all baselines on 27 of 30 RelBench v1 tasks with improvements up to 25% (on rel-trial site-success) [13]. More than 4% improvement over standard heterogeneous GNN on 17 of 30 tasks [13]. Gains are most pronounced on datasets with complex primary-foreign key structures, particularly rel-f1 [13]. The rel-stack self-loop (posts->posts) presents a unique challenge not seen in other datasets [13].

### Per-Database Average Classification Gap (v1)

Averaging across classification tasks per database from v1 results [15]: rel-amazon +19.24 AUROC (2 tasks), rel-hm +14.67 (1 task), rel-f1 +2.69 (2 tasks), rel-stack +26.32 (2 tasks), rel-trial -1.49 (1 task), rel-event +5.27 (2 tasks), rel-avito +12.73 (2 tasks).

## Part C: Trophic Coherence Methodology Guide

### Standard Definition (Johnson et al. 2014)

The trophic level of a node is defined as s_i = 1 + (1/k_in_i) * sum_j(a_ji * s_j), where a_ji = 1 if edge j->i exists, and k_in_i is the in-degree [16]. Basal nodes (in-degree 0) are assigned s = 1 by convention [16]. The trophic difference for each directed edge i->j is x_ij = s_j - s_i [16]. A key mathematical property is that the mean trophic difference always equals exactly 1 when there are no self-loops [16]. The trophic incoherence parameter is q = sqrt(mean(x^2) - 1), which equals the standard deviation of the trophic differences when the mean is 1 [16]. q = 0 means perfect coherence: all edges span exactly one level [16]. The computation requires that every node has a path from at least one basal node, and at least one basal node must exist [16]. The matrix formulation is: Lambda * s = v, where Lambda = diag(k_in) - A^T, and v is the vector of in-degrees [16].

### Generalized Definition (MacKay, Johnson & Sansom 2020)

The generalized formulation solves Lambda * h = v where Lambda = diag(u) - W - W^T (a graph Laplacian), u_n is total weight (in + out), and v_n is the imbalance (in-weight minus out-weight) [17]. The generalized incoherence is F_0 = sum(w_mn * (h_n - h_m - 1)^2) / sum(w_mn), which is a weighted mean squared deviation of height differences from unity [17]. F_0 ranges in [0,1]: F_0 = 0 is perfectly coherent, F_0 = 1 is maximally incoherent [17]. The KEY ADVANTAGE is that this definition does NOT require basal nodes and works on ANY directed network [17]. It has an electrical interpretation where edge weights are conductances and imbalance is injected current [17]. This formulation is NOT implemented in NetworkX and requires custom implementation [17, 18].

### NetworkX Implementation

NetworkX provides three functions for trophic analysis [18]: trophic_levels() constructs a normalized adjacency matrix, removes basal nodes (identified as in-degree == 0), and solves (I-p)^{-1} via matrix inversion [18]. trophic_differences() computes x_ij = s_j - s_i for each edge [18]. trophic_incoherence_parameter(G, cannibalism=False) computes np.std() of all trophic differences [18]. The cannibalism parameter controls self-loop handling: when False (default), self-loops are removed via nx.selfloop_edges() before computing differences; when True, self-loops are included, contributing trophic difference 0 [18]. The function raises NetworkXError with message 'This graph has no basal nodes' when no in-degree-0 nodes exist, and 'not every node has path from basal node' when unreachable nodes exist or matrix inversion fails [18]. The @not_implemented_for('undirected') decorator restricts to directed graphs [18].

IMPORTANT SUBTLETY: NetworkX uses np.std() (actual standard deviation) rather than sqrt(mean(x^2) - 1) [18]. When mean(x) = 1 (no self-loops), these are equivalent since var(x) = mean(x^2) - mean(x)^2 = mean(x^2) - 1 [18]. With self-loops and cannibalism=True, mean(x) < 1, so std(x) differs from sqrt(mean(x^2) - 1).

### Looplessness Connection (Johnson and Jones 2017)

Trophic coherence determines feedback loop structure through a 'loop exponent' tau [19]. The expected number of cycles of length nu scales as m_nu proportional to e^(tau*nu) [19]. Two regimes exist: when tau < 0 (high coherence, small q), cycles decrease exponentially with length (loopless regime); when tau > 0 (low coherence, large q), cycles increase exponentially (loopful regime) [19]. The leading eigenvalue of the adjacency matrix satisfies lambda_1 approximately equals e^tau [19]. Empirically, this framework correctly classified 87% of 62 real networks into loopless vs loopful regimes, and 74% of food webs had negative tau [19]. RELEVANCE TO RELBENCH: Schema cycles (like rel-stack posts->posts self-loop) are exactly the structures that make GNN message passing harder. High coherence implies fewer feedback loops, hence a cleaner message passing hierarchy that is potentially easier for GNNs to learn [19].

### Edge Cases for RelBench Schemas

**Self-loops**: Only rel-stack has a self-loop (posts->posts via ParentId) [3]. Use NetworkX cannibalism=False (default) to exclude self-loops from q computation [18]. Also compute with cannibalism=True for comparison. Without self-loop: q = 0.298; with self-loop (using std): q = 0.412.

**No basal nodes**: NONE of the 11 RelBench databases has this problem [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]. All 11 databases have at least one table with in-degree 0 in the FK->PK direction. If a database DID have all tables referencing each other (full cycle at schema level), the standard definition would fail and the generalized MacKay 2020 definition [17] should be used instead.

**Very small graphs**: rel-amazon and rel-hm (3 tables, 2 edges each) [1, 4] and rel-salt (4 tables, 3 unique edges) [9] have q=0 trivially due to topological simplicity. With only 2-3 edges, q has limited discriminative power.

**Parallel edges**: Four databases have parallel FK edges: rel-event (user_friends->users x2) [5], rel-arxiv (citations->papers x2) [10], rel-salt (salesdocumentitem->customer x4) [9], rel-stack (postLinks->posts x2) [3]. For standard trophic coherence on the simple graph, collapse parallel edges. For weighted analysis, each FK column contributes weight 1. The result is identical because all parallel edges connect the same level pair.

**Direction convention**: FK->PK (child->parent, detail->master) matches prey->predator: detail tables (data producers/sources) point to master tables (data consumers/aggregators). Junction/detail tables with no incoming FKs = basal species. Master tables with no outgoing FKs = top predators (sinks).

## Part D: Preliminary Trophic Coherence Computations

Using the standard definition [16] on the simple schema graphs (collapsing parallel edges, direction FK->PK), I computed trophic levels and the incoherence parameter q for all 11 databases.

### Databases with Perfect Coherence (q = 0)

**rel-amazon** (q=0): Trophic levels: review=1.0, product=2.0, customer=2.0. All edges span exactly 1 level [1, 16].

**rel-hm** (q=0): Trophic levels: transactions=1.0, article=2.0, customer=2.0. Identical structure to rel-amazon [4, 16].

**rel-salt** (q=0): Trophic levels: salesdocumentitem=1.0, salesdocument=2.0, customer=2.0, address=3.0. Clean chain with branch, all edges span 1 level [9, 16].

**rel-arxiv** (q=0): Trophic levels: citations=1.0, paperCategories=1.0, paperAuthors=1.0, papers=2.0, categories=2.0, authors=2.0. Star topology, all edges span 1 level [10, 16].

**rel-f1** (q=0): Trophic levels: results=1.0, standings=1.0, constructor_results=1.0, constructor_standings=1.0, qualifying=1.0, races=2.0, drivers=2.0, constructors=2.0, circuits=3.0. Despite 9 tables and 13 edges, this is a perfectly hierarchical 3-level schema where every edge connects adjacent levels [2, 16].

### Databases with Non-Zero Incoherence

**rel-trial** (q=0.245): Trophic levels: 9 basal tables at s=1.0, outcomes=2.0, interventions/conditions/facilities/sponsors=2.0, studies=2.1. The incoherence arises from the outcome_analyses->studies shortcut (bypasses outcomes->studies). Studies gets non-integer level 2.1 due to mixed-depth incoming edges (nine from level 1 and one from level 2) [7, 16]. Trophic differences range from 0.1 (outcomes->studies) to 1.1 (basal->studies).

**rel-avito** (q=0.247): Trophic levels: 3 stream tables at 1.0, AdsInfo=2.0, SearchInfo=2.0, UserInfo=2.333, Location=3.0, Category=3.0. Incoherence from UserInfo receiving edges from both level-1 streams and level-2 SearchInfo [6, 16].

**rel-stack** (q=0.298, cannibalism=False): Trophic levels (excl self-loop): 5 basal tables at 1.0, posts=2.0, users=2.2. Incoherence from shortcut edges: multiple basal tables connect to both posts (level 2.0) and users (level 2.2), creating differences of 1.0 and 1.2 respectively, while posts->users has difference only 0.2 [3, 16, 18]. With cannibalism=True (including self-loop), the standard deviation rises to q=0.412 because the self-loop adds a difference of 0 [18].

**rel-event** (q=0.354): Trophic levels: event_attendees=1.0, event_interest=1.0, user_friends=1.0, events=2.0, users=2.25. Incoherence from shortcut edges: event_attendees and event_interest connect to both events (diff=1) and directly to users (diff=1.25), while events->users has difference only 0.25 [5, 16].

**rel-mimic** (q=0.435): Trophic levels: procedureevents=1.0, chartevents=1.0, d_items=2.0, icustays=2.0, admissions=2.333, patients=2.583. High incoherence from extensive shortcuts: procedureevents and chartevents directly FK to patients (diff=1.583) despite the chain icustays->admissions->patients existing. Edge differences range from 0.25 (admissions->patients) to 1.583 (procedureevents->patients) [11, 16].

**rel-ratebeer** (q=0.468): HIGHEST incoherence across all 11 databases. Trophic levels span 5 effective depth levels: beer_ratings/beer_upcs/favorites/place_ratings=1.0, availability=2.0, beers/users=2.25, places=2.5, brewers/beer_styles=3.25, states/place_types=3.875, countries=3.906. Multiple alternative paths create a wide range of trophic differences from 0.031 (states->countries) to 1.906 (availability->countries) [8, 16].

### Summary Table

| Database | Tables | FK Edges | Self-loops | q | Topology |
|----------|--------|----------|------------|-------|----------|
| rel-amazon | 3 | 2 | 0 | 0.000 | Simple star |
| rel-hm | 3 | 2 | 0 | 0.000 | Simple star |
| rel-salt | 4 | 3 | 0 | 0.000 | Chain+branch |
| rel-arxiv | 6 | 5 | 0 | 0.000 | Star |
| rel-f1 | 9 | 13 | 0 | 0.000 | Perfect 3-level hierarchy |
| rel-trial | 15 | 15 | 0 | 0.245 | Star with shortcut |
| rel-avito | 8 | 11 | 0 | 0.247 | Multi-path |
| rel-stack | 7 | 10 | 1 | 0.298 | Two-hub with self-loop |
| rel-event | 5 | 6 | 0 | 0.354 | Hierarchical with shortcuts |
| rel-mimic | 6 | 11 | 0 | 0.435 | Chain with shortcuts |
| rel-ratebeer | 13 | 21 | 0 | 0.468 | Complex multi-path |

### Preliminary Correlation with GNN Performance: INCONCLUSIVE

Comparing trophic coherence q with average GNN-vs-LightGBM classification gap (AUROC points) from v1 results [15]:

- q=0 group: rel-amazon (+19.2), rel-hm (+14.7), rel-f1 (+2.7) -> average gap +12.2 AUROC
- q>0 group: rel-avito (+12.7, q=0.247), rel-trial (-1.5, q=0.245), rel-stack (+26.3, q=0.298), rel-event (+5.3, q=0.354) -> average gap +10.7 AUROC

There is NO clear monotonic relationship between q and GNN advantage [15]. The enormous variance WITHIN each group undermines simple correlation: rel-f1 (q=0, perfectly coherent) has only +2.69 gap while rel-stack (q=0.298, moderately incoherent) has the largest gap at +26.32 [15].

Several confounding factors explain this: (1) Task difficulty and nature varies across databases [12, 15]; (2) Data volume and feature richness differ dramatically [12]; (3) The basic heterogeneous GNN may not optimally exploit schema structure [13]; (4) rel-stack has uniquely high GNN advantage possibly due to temporal/engagement patterns rather than schema structure [15]; (5) rel-trial study-outcome is the only task where LightGBM beats GNN, possibly due to text-heavy clinical features [15].

Critically, the RelGNN paper reports gains are MOST PRONOUNCED on rel-f1 (the complex schema with q=0) [13]. This suggests that schema complexity (number of tables, hub/bridge structure) matters more than trophic incoherence for advanced GNN architectures. The basic heterogeneous GNN may not fully exploit the hierarchical structure that trophic coherence measures [13].

**Confidence Levels**: HIGH for schema data (extracted directly from source code) [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]. HIGH for performance data (from published papers) [14, 15]. MODERATE for trophic computations (hand-computed from schema edge lists, should be verified programmatically using NetworkX). LOW for correlation conclusions (only 7 v1 data points with many confounders).

**What would change conclusions**: (1) Programmatic verification of q values using NetworkX on actual schema graphs; (2) Per-task rather than per-database correlation analysis; (3) Including v2 performance data for rel-ratebeer (q=0.468) and rel-mimic (q=0.435); (4) Testing whether the generalized F_0 measure [17] shows different patterns than standard q; (5) Investigating whether the looplessness framework [19] provides better discrimination by computing the loop exponent tau rather than raw q.

## Sources

[1] [RelBench Amazon dataset source code](https://github.com/snap-stanford/relbench/blob/main/relbench/datasets/amazon.py) — Exact FK schema definition for rel-amazon: 3 tables (product, customer, review), 2 FK edges from review

[2] [RelBench F1 dataset source code](https://github.com/snap-stanford/relbench/blob/main/relbench/datasets/f1.py) — Exact FK schema for rel-f1: 9 tables, 13 FK edges, perfectly hierarchical 3-level structure

[3] [RelBench Stack dataset source code](https://github.com/snap-stanford/relbench/blob/main/relbench/datasets/stack.py) — FK schema with unique self-loop (posts to posts via ParentId), 7 tables, 11 FK edges

[4] [RelBench H&M dataset source code](https://github.com/snap-stanford/relbench/blob/main/relbench/datasets/hm.py) — Exact FK schema: 3 tables (article, customer, transactions), 2 FK edges in star topology

[5] [RelBench Event dataset source code](https://github.com/snap-stanford/relbench/blob/main/relbench/datasets/event.py) — FK schema: 5 tables with parallel edges (user_friends to users via 2 columns), 7 total FK edges

[6] [RelBench Avito dataset source code](https://github.com/snap-stanford/relbench/blob/main/relbench/datasets/avito.py) — FK schema: 8 tables, 11 FK edges, multi-level stream to entity to dimension topology

[7] [RelBench Trial dataset source code](https://github.com/snap-stanford/relbench/blob/main/relbench/datasets/trial.py) — Largest v1 schema: 15 tables, 15 FK edges, star centered on studies with outcome_analyses shortcut

[8] [RelBench RateBeer dataset source code](https://github.com/snap-stanford/relbench/blob/main/relbench/datasets/ratebeer.py) — Most complex schema: 13 tables, 21 FK edges, 5 depth levels, highest trophic incoherence

[9] [RelBench SALT dataset source code](https://github.com/snap-stanford/relbench/blob/main/relbench/datasets/salt.py) — FK schema: 4 tables with 4 parallel customer party-role FK edges, chain topology

[10] [RelBench arXiv dataset source code](https://github.com/snap-stanford/relbench/blob/main/relbench/datasets/arxiv.py) — FK schema: 6 tables with parallel citations to papers edges, star topology

[11] [RelBench MIMIC dataset source code](https://github.com/snap-stanford/relbench/blob/main/relbench/datasets/mimic.py) — FK schema: 6 tables, 11 FK edges, hierarchical chain with extensive shortcut edges

[12] [RelBench: A Benchmark for Deep Learning on Relational Databases (NeurIPS 2024)](https://arxiv.org/html/2407.20060v1) — Original RelBench v1 paper defining 7 databases, 30 tasks, baseline results across entity classification, regression, and recommendation

[13] [RelGNN: Composite Message Passing for Relational Deep Learning (ICML 2025)](https://arxiv.org/html/2502.06784v2) — SOTA on 27/30 v1 tasks with up to 25% improvement; discusses schema complexity effects on GNN performance and identifies rel-f1 hub structure

[14] [RelBench v2: A Large-Scale Benchmark and Repository for Relational Data](https://arxiv.org/html/2602.12606v1) — 4 new databases (arxiv, salt, ratebeer, mimic) with autocomplete and forecasting tasks; detailed performance tables

[15] [Tackling prediction tasks in relational databases with LLMs (Rel-LLM)](https://arxiv.org/html/2411.11829v1) — Exact AUROC and MAE numbers for LightGBM and RDL across all 7 v1 databases and 21 tasks

[16] [Trophic coherence determines food-web stability (Johnson et al. 2014)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4273378/) — Original definition of trophic levels, differences, and incoherence parameter q with matrix formulation

[17] [When do networks have distinct ground states? (MacKay, Johnson & Sansom 2020)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7540772/) — Generalized trophic coherence F_0 via Laplacian; works without basal nodes; range [0,1]; not in NetworkX

[18] [NetworkX trophic coherence implementation](https://networkx.org/documentation/stable/_modules/networkx/algorithms/centrality/trophic.html) — Python implementation with cannibalism flag, matrix inversion approach, and exception handling for basal nodes

[19] [Looplessness in networks is linked to trophic coherence (Johnson & Jones 2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5465891/) — Loop exponent tau links coherence to cycle abundance; two regimes; 87% classification accuracy on 62 real networks

## Follow-up Questions

- Does the generalized trophic incoherence F_0 (MacKay 2020) show a different correlation pattern with GNN performance than standard q, particularly for databases where q=0 trivially due to small size?
- Would computing trophic coherence on the INSTANCE-level heterogeneous graph (actual rows as nodes, not just tables) provide more discriminative signal for predicting GNN learnability than the schema-level computation?
- Can the trophic coherence hypothesis be rescued by conditioning on schema size, or does the RelGNN finding that hub/bridge structure matters more than shortcut complexity suggest a fundamentally different structural measure is needed?

---
*Generated by AI Inventor Pipeline*

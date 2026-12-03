# FISH2 GC34 Fig3 group classification

Run the frozen K=6 analysis on 113 with the E043 concat cohort:

    /home/cyf/miniconda3/envs/cellmap_organelle/bin/python -B exp/fig3_member_both/final.py "$DATA" "$OUT"

DATA is the fish2_downstream archive containing the GC34 directories named in the script. Use a fresh output directory. The manifest records all input paths and hashes. The script fits new classifiers and checks predictions against the paired archived cohort before writing the matrices.

Each instance anchors one skeleton group of up to six members including itself. The archived greedy group construction uses pairwise skeleton distance strictly below 80 micrometres. Repeated member sets are retained. In each group, members receive normalized inverse square root membership frequency weights. Train LR on weighted group embeddings using center labels and balanced class weights. Infer member log scores, average within groups, and weight group votes by the square root of the weighted mean inverse frequency.

Cell type uses separate axon and dendrite models, within-compartment groups, neuron-level outer folds, and the historical per-compartment training subset. The relative weights of axon and dendrite are proportional to group counts. Score neurons with at least five eligible centers.

Compartment uses geometry-only groups within each neuron and one binary model trained on all outer-training neurons. Instance scores combine all covering groups. A second, annotated-scope readout directly combines each center group's score once, with its novelty weight, within the candidate scope. The additional via_mito_prediction column averages the already aggregated instance scores. Annotated scopes supply evaluation units and membership, not candidate generation or classification inputs. This is an evaluation on known axon/dendrite instances and scopes, not a whole-neuron compartment discovery benchmark.

In each confusion matrix the rows denote truth and the columns denote predictions. PDFs share the row-fraction color scale. Counts, row fractions, out-of-fold predictions, metrics and source hashes accompany the panels. The preceding sweep.py reproduces the cell-type K comparison over K=1 to 10.

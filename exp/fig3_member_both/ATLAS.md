# Group means on the Full326 Fig3 cohort

Run the following in order with the GC34 cellmap_organelle environment on 113, a fresh output folder and fish2_downstream as DATA:

    python atlas_geometry.py "$DATA" "$OUT"
    python atlas_plot.py "$DATA" "$OUT"
    python atlas_scores.py "$DATA" "$OUT"

The first script reads the original full326_QC_noC1 rows in embedding order and projects mask centroids onto each neuron's SWC with the historical path_geometry helper. The atlas uses anonymous skeleton neighbors in the same neuron regardless of compartment. Greedy groups have at most six members and pairwise path distance below 80 µm. Each center is retained; identical member sets can have identical group means. The input to the atlas is an arithmetic mean of raw concat embeddings. UMAP and the 24-way spectral partition use separate preprocessing as in Fig3. Atlas clusters are newly fitted, and their indices have no correspondence to instance clusters.

The third script uses the original member_both training and scoring folds and compartment-restricted groups for the known ten classes. It verifies the 257 archived neuron predictions, then joins a score to the atlas only when the center ID and the entire member set match. The true-class probability is a softmax of the weighted mean member log scores. Signed contribution is the group margin for the true class versus the strongest neuronal competitor, times its actual normalized vote in the neuron. Summed contributions reproduce the full neuronal margin. Select at most ten groups per type and readout, at most one per neuron. In each facet gray denotes the entire atlas, teal denotes eligible groups of that type, and orange denotes selected examples. Selection is descriptive; it does not estimate biological specificity or cluster stability.

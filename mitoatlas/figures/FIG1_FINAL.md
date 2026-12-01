
# FISH2 Fig1

The editable layouts live in Fig1.ai and Extended_Fig1.ai. Figure source
assets are grouped under Fig1 in the local illustration folder. The tables
below distinguish the final asset set from links still stored in Illustrator.

## Main figure

| Panel | Content | Final asset |
| --- | --- | --- |
| a | Fixed FISH2 QC Concat UMAP with volume and four illustrative guide branches | FISH2_Volume_Tree/FISH2_UMAP_unnumbered_branches.pdf and FISH2_UMAP_volume_colorbar.pdf |
| b | Vertical tree of 83 selected meshes and manually placed EM sections | FISH2_Volume_Tree/FISH2_vertical_mesh_tree.pdf, FISH2_paths_mesh_volume_colorbar.pdf, FISH2_mesh_scale_3um.pdf and EM_sections/ |

Panel a retains the existing 27,108 coordinates from 326 neurons after C1
exclusion. The UMAP was fit previously on PCA50 of the E043 VICReg Concat
embedding with cosine distance, 30 neighbors, minimum distance 0.1 and
seed 20261120, then rotated −37° for the layout. Raw-mask volume is voxel
count × 8 × 8 × 30 nm³. The point palette is reversed GnBu, with small
volumes dark blue and large volumes pale green on a logarithmic scale.
The guide branches were designed in the fixed UMAP and connected through
local UMAP neighbors. They serve as visual examples across the embedding.

Panel b preserves the same guide topology as an orthogonal diagram.
Specimens increase strictly in measured volume within each of the seven
displayed segments. The meshes share one orthographic physical scale.
Lines and meshes use a separate purple–pink log-volume palette that saturates
at 0.2 µm³. The saved mesh tree uses the two same-edge exchanges M065 → M067
and M092 → M090. Illustrator's final numbering is 2 at the upward UMAP tip,
1 at the upper-right tip, 4 at the short middle-right tip, and 3 at the
long lower-right tip. The corresponding columns in the tree are 1, 2, 3, 4
from left to right. Code segment B maps to label 1, A to 2, D to 3 and C to 4.

The EM panels use the exact selected native XY layers. Each view comes
from the source FISH2 EM at 8 × 8 × 30 nm, with a crop adapted to the
instance's nearby mask extent. Source pixels inside each valid mask were
checked against the saved instance EM before overlay. Small selected views
were tightened further for publication. Teal outlines use the matched
instance mask and each panel has a calibrated 250 nm ruler. The frozen
bank has 30 sections; the Illustrator layout places a subset of this bank.

The current saved main Illustrator document still contains links to earlier
project outputs for the UMAP, horizontal UMAP colorbar, tree, and EM panels.
The tree PDF was verified byte-identical to its Fig1 copy. The two UMAP
PDF links point to earlier exports with the same layout and volume encoding.
The purple–pink legend is already linked inside Fig1. Use the final Fig1
asset paths above for future revisions. The layout and links were left as saved.

## Supplementary figure

| Panel | Content | Source |
| --- | --- | --- |
| a | Detector / initial segmentation and SAM2 repair example | Fig1/dense_roi and Fig1/SAM2_repair_108155651_1609 |
| b | Upright 88-instance morphology atlas | FISH2_Morphology_Overview/FISH2_morphology_volume_complexity.pdf |
| e | Six handcrafted features on the same fixed UMAP as main a | FISH2_UMAP_Morphology_Features |

For supplementary a, the top row shows three aligned views of Z index 0
in the same 768 × 768 ROI [1056, 1136, 1824, 1904) in XY. The inputs were
the repaired 2500 × 2500 × 250 source volume and the e16 DET-SAM checkpoint.
The export used the first ten slices, tile core 128, stride 64, halo 30,
box-score and mask-probability cutoffs of 0.20, and 26-connected mask
components before global instance postprocessing. Displayed boxes are
actual detector proposals matched to foreground components. A small red
component was suppressed in the illustration; the local dense_roi
figure_metadata.json records the display-only exclusion. The versioned
first-slice exporter in the JaneliaEM workspace is
scripts/export_fish2_first_slice_panels.py at ecba05f8. It requires its
original detector runtime, including viz_f2500v2_raw_boxes. Model and
repair implementations live in the separate FISH2_mitoSeg repository.
The lower strip uses the saved SAM2 demonstration for body 108155651,
instance 1609, with the prompt at global Z 6622. The linked panels use
initial layers 6595, 6596 and 6622 and repaired layers 6624, 6625 and 6635.
Those exact repair PNGs are retained as local figure assets. This branch
does not claim a reproduced SAM2 run for this demonstration.

For supplementary b, the atlas is an 11-volume-column × 8-complexity-level
selection. Volume increases rightward, complexity upward. The complexity
levels come from the reviewed selection bins, including within-band ranks
for the inserted volume rows. Colors interpolate the two displayed axes
from a shared purple origin to pink (volume) and cyan (complexity). All
meshes were rendered at one scale and rotated 90° in the image plane.
The physical ruler is 1 µm.

For supplementary e, the illustrated order is Diameter, PC1 cross-sectional
area, PC1 length, PC1 symmetry, SBI and Surface area. Diameter and PC1 length
are in µm, cross-sectional and surface area in µm². Those four panels use
log color scales. SBI and PC1 symmetry use linear scales. Each panel clips
its color mapping at the first and 99th percentiles. One QC UMAP point has
no handcrafted feature record and is rendered gray. Each panel and its
horizontal legend are independent files.

## Reproduce the exports

Use the frozen Fig1 coordinates and saved selections. The commands below
refer to data directories outside Git. Preserve the original frozen
tables rather than reselecting instances from a fresh computation.

| Name | Existing frozen input |
| --- | --- |
| COORDS | fish2_qc_umap_volume_gnbu_20261129/umap_volume.csv.gz |
| QC | full326_QC_noC1 |
| TREE | fish2_qc_umap_volume_tree_20261129 |
| ORDERED | fish2_reviewed_volume_branches_20261130_v2/ordered_selections.csv |
| CANDIDATES | fish2_umap_tree_review_20261129_v2/candidates.csv |
| ROOT_ADDITIONS | fish2_tree_root_user_additions_20261130.csv |
| ATLAS_SELECTION | selected_mesh_grid_11x8_reviewed_20261129/plotted_selections.csv |
| SECTIONS | fish2_tree_selected_sections_user_20261130.csv |
| REVIEW | fish2_tree_adaptive_sections_20261130_v2 |
| EM_SOURCE | precomputed://https://storage.googleapis.com/fish2-derived/em_sofima_240112 |

In a Python environment with NumPy, pandas, SciPy, scikit-image, Pillow
and Matplotlib, run these modules from the repository root. CloudVolume
is also needed to recreate REVIEW from native EM.

```bash
python -m mitoatlas.figures.fish2_volume_tree_vertical \
  "$COORDS" "$TREE" "$QC" "$ORDERED" "$TREE_OUT" \
  --candidates "$CANDIDATES" --root-additions "$ROOT_ADDITIONS" \
  --mesh-color-max .2 --replace M065 M067 --replace M092 M090
python -m mitoatlas.figures.fish2_vertical_volume_colorbars \
  "$TREE_OUT/shown_instances.csv" "$LEGEND_OUT"

# Recreate REVIEW only if the saved review assets are unavailable.
python -m mitoatlas.figures.fish2_wide_section_review \
  "$TREE_OUT/shown_instances.csv" "$QC" "$REVIEW" --source "$EM_SOURCE"
python -m mitoatlas.figures.fish2_export_selected_sections \
  "$SECTIONS" "$REVIEW" "$SECTIONS_OUT"

python -m mitoatlas.figures.fish2_bivariate_mesh_overview \
  "$ATLAS_SELECTION" "$QC" "$ATLAS_OUT"
python -m mitoatlas.figures.fish2_fig1_feature_umaps \
  "$COORDS" "$QC/handcrafted_features22.csv" "$FEATURE_OUT"
```

Each module writes a run manifest with input hashes. Preserve the section
export order within each segment when assigning the final numbered file
names. The Illustrator annotations and placement are manual.

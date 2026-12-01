# Scripts

| Scripts | Purpose |
|---|---|
| `highlight_cues`, `reflection_cues` | cue extraction |
| `cue_model`, `cue_analysis`, `reflection_eval`, `rating_ceiling` | cue-model evaluation, error analysis, noise ceiling |
| `cue_illum_holdout`, `unet_illum_holdout` | material x illumination hold-out |
| `shape_masks`, `shape_holdout`, `shape_figures` | leave-one-shape-out |
| `stereo_render`, `stereo_residual`, `stereo_matching` | stereo-residual pilot (Blender) |
| `stereo_dataset`, `stereo_targets`, `train_highlight`, `serrano_highlight_eval` | training and evaluating highlight-map networks |
| `serrano_shape_render`, `serrano_render_eval`, `data_overview`, `false_highlight_figure` | diagnosis of the transfer failure |
| `merl_fit` | Principled BSDF fits of the MERL BRDFs |
| `gloss_edit`, `gloss_edit_eval`, `tshrnet_eval` | detectors and edits of existing gloss, scored against the true specular pass |
| `highlight_synthesis`, `photo_gloss` | specular layer for matte objects, on renders and on photographs |
| `normal_estimation` | normals from one image (silhouette inflation, MoGe-2, Marigold) |
| `specular_separation`, `photo_suppress` | gloss suppression and the matte / glossy judgement by a shading fit, on renders and on photographs |
| `intrinsic_model`, `intrinsic_eval` | gloss suppression with the intrinsic decomposition of Careaga & Aksoy |

Scripts that import `bpy` run inside Blender (`blender -b --factory-startup -P <script> -- <args>`). The others run as
`python -m scripts.<name>`.

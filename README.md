# gloss-perception-lab

![Gloss added to painted peaches](assets/peaches_gloss.jpg)

Adding gloss to matte objects and removing it from glossy ones, in single images. Above: the peaches of a still-life
painting of 1816 (signed Raphaelle Peale; public domain), as painted and with gloss added at two roughness settings.

- **Adding gloss.** Surface normals are estimated from the image (MoGe-2), the lighting is read from the object's own
  shading, and a specular layer is computed from the two: a sheen over the lit side plus highlights. The object keeps
  its chromaticity and its mean luminance. It suits round objects with clear shading and a medium or dark body
  colour, such as fruit.
- **Removing gloss.** On a clean single object, diffuse shading is fitted to the normals and what exceeds it is
  removed. On real photographs an intrinsic image decomposition (Careaga & Aksoy) does the job.

![Gloss added to matte grapes](assets/grapes_gloss.jpg)

*Gloss added to a public-domain photograph of grapes covered with bloom (`scripts/photo_gloss.py`).*

![Gloss suppressed on a bronze statue](assets/suppress_buddha.jpg)

*Gloss removed with the intrinsic decomposition (`scripts/intrinsic_eval.py`): input, result, and the removed part.*

## Findings

| Topic | Result | Page |
|---|---|---|
| Adding gloss | Highlights alone look like paint; a sheen over the whole lit side makes them read as gloss. The amount of specular light predicted from the shading fit matches real renders. | [GLOSS_SYNTHESIS](docs/GLOSS_SYNTHESIS.md) |
| Removing gloss | The shading fit is the most accurate method on clean single objects (error 4.4-5.2 against 8.3-10.4 without an edit) and tells matte from glossy there, but breaks on photographs. Adding gloss and removing it again does not return the original. | [GLOSS_SUPPRESSION](docs/GLOSS_SUPPRESSION.md) |
| Normals from one image | MoGe-2 gives 13 deg mean error on matte renders, against 24-28 deg for Marigold and silhouette inflation. The sheen survives estimated normals; the position of narrow highlights does not. | [NORMALS](docs/NORMALS.md) |
| Editing existing gloss | A gloss map finds compact highlights but not the specular component as a whole, which is spread over the surface. Scaling a per-pixel specular share is the right edit. | [GLOSS_EDIT](docs/GLOSS_EDIT.md) |

Earlier work predicted human gloss ratings (Serrano et al. 2021) from images and did not generalize beyond one shape:
[RATING_MODELS](docs/RATING_MODELS.md), [STEREO_HIGHLIGHT](docs/STEREO_HIGHLIGHT.md).

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Some scripts need more packages, external code or Blender; `requirements.txt` lists them per script. Model weights
are fetched from the Hugging Face hub on first use.

## Data

Serrano et al. (2021): 42,120 images (520 materials x 9 shapes x 9 illuminations) with median 1-7 ratings, from
https://mig.mpi-inf.mpg.de/. Put `Serrano_SIGG2021_PerceptualRatings.xlsx` in `data/serrano/`, then fetch images per
shape directly from the remote zip:

```powershell
.\.venv\Scripts\python.exe -I scripts\fetch_serrano_images.py --geometry sphere --size 256 --workers 8
.\.venv\Scripts\python.exe -I scripts\make_serrano_manifest.py --image-root data\serrano\images --out data\serrano\manifest_sphere.csv
```

`data/`, `runs/` and `external/` are not tracked.

## Code

```
src/      U-Net (scalar or map head), LoG input features and gloss map, dataset with material-group split, training
scripts/  cue extraction, evaluations, rendering, gloss synthesis and suppression, figures
```

What each script does: [docs/SCRIPTS.md](docs/SCRIPTS.md). References: [docs/REFERENCES.md](docs/REFERENCES.md).

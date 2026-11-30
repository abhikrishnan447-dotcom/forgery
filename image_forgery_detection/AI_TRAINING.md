# AI training and GPU setup

The Django integration is ready to load a locally trained checkpoint. No model
weights or dataset are included in this repository. Until a checkpoint exists,
uploads remain **Inconclusive** and no confidence, forgery type, or heatmap is
invented.

## 1. Prepare a GPU environment

Use a separate environment for model training so the Django runtime stays light.
The project environment currently uses Python 3.14; the current PyTorch Windows
instructions list Python 3.10–3.14. Choose the CUDA build that matches the NVIDIA
GPU and driver from the official PyTorch installer selector. Do not install the
full CUDA Toolkit unless another tool requires it; the selected PyTorch wheel
contains its runtime libraries. See [PyTorch's Windows setup](https://pytorch.org/get-started/locally/)
and [available official wheel commands](https://pytorch.org/get-started/previous-versions/).

In PowerShell, from `image_forgery_detection/`:

```powershell
py -3.14 -m venv .venv-ml
.\.venv-ml\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-ml.txt
```

Then choose **Windows / Pip / Python / CUDA** in the official PyTorch install
selector and run the command it gives. The CUDA version changes over time and
depends on the installed driver and GPU; use that selector instead of copying a
stale wheel command. Check the installation:

```powershell
nvidia-smi
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU')"
```

If there is no supported NVIDIA GPU, use a hosted GPU notebook such as Colab or
run a small smoke test on CPU. CPU training on the full dataset will be slow.
If CUDA reports false, fix the driver / PyTorch wheel mismatch before training.

## 2. Obtain and organize DEFACTO

Use the official DEFACTO access response and follow its dataset and source-image
terms. DEFACTO documents separate copy-move and splicing subsets, binary
`probe_mask` annotations for tampered pixels, and donor masks for source pixels.
Use the probe mask as the localization target. Do not add inpainting or face
morphing examples to this model; its output classes are original, copy-move,
and splicing. See the [official DEFACTO description](https://defactodataset.github.io/).

Keep source data outside Git, for example under `training_data/defacto/`. Build a
UTF-8 CSV with these columns:

```csv
image_path,mask_path,label,source_group,split
copymove/probe/001.jpg,copymove/probe_mask/001.png,copy_move,coco-000001,
splicing/probe/002.jpg,splicing/probe_mask/002.png,splicing,coco-000002,
coco/train2017/000001.jpg,,original,coco-000001,
```

Paths may be absolute or relative to the `--data-root`. Leave `split` blank to
let the script create an 80/10/10 group split. Masks for forged samples must be
single-channel or RGB images with positive pixels in the manipulated region;
original samples use an empty mask path. Include clean source images for the
`original` class.

Use `source_group` to prevent related content crossing train, validation, and
test. Derive it from the source COCO image IDs in DEFACTO metadata. For splicing,
build connected components over both the base-image and donor-image IDs, so a
source image used as a donor cannot leak into another split. Keep every edited
variant and clean source belonging to one component together. Review the split
CSV before training and confirm all three classes exist in all three splits.

### Copy-move files supplied separately

For the `copymove_img/` and `copymove_annotations/` folder layout, a source-ID
CSV maps each graph stem to its COCO image ID. The manifest builder uses that
saved mapping to pair forged images and `probe_mask` files, without reopening
the graph JSONs. Each graph also points to a clean MSCOCO source image. Those
original images are required for the original/copy-move classifier and are
**not** in the two copy-move folders themselves. The graph records source paths under
`MSCOCO/images/train2017/`, so the required source dataset is **COCO 2017
train images**. The official `train2017.zip` is listed as 118K images / 18 GB.
The source graph IDs do not need separate COCO annotation archives or
`val2017.zip`; DEFACTO's graph and probe masks already provide the metadata used
here. See the [official COCO downloads page](https://cocodataset.org/#download).

I generated `training_data/defacto/missing_coco_sources.csv` from the graph
filenames and verified the graph/source-ID naming convention against graph
metadata. It lists 18,194 unique source image IDs and relative paths. The current
dataset folders do not contain `MSCOCO/images/train2017/`, so all 18,194
originals are currently missing.

The generated CSV is ignored with the dataset data, so it is not committed.
If it is missing in a fresh checkout, generate it once (this lists graph
filenames and reads only a small metadata sample; it does not redo the prior
image/mask filename matching):

```powershell
python -m detection.ai.list_defacto_copymove_sources `
  --annotations-root D:\downloads\copymove_annotations `
  --coco-root D:\downloads `
  --output training_data\defacto\missing_coco_sources.csv
```

Download the official `train2017.zip` (about 18 GB). For the selective extraction
below, total free space on the archive/output drive must cover the 18 GB ZIP plus
the exact expanded size of the 18,194 selected originals and a small safety
margin. The selected expanded size is encoded in the ZIP's central directory;
the extractor reports that exact value and checks that space remains before
extracting. Thus the total is `ZIP size + selected-image bytes + margin`; it is
not knowable from the source filenames alone. If extracting the full archive,
reserve roughly 36 GB while retaining the ZIP, in addition to the DEFACTO files.

```powershell
python -m detection.ai.extract_defacto_copymove_sources `
  --zip D:\downloads\train2017.zip `
  --source-list training_data\defacto\missing_coco_sources.csv `
  --output-root D:\downloads
```

After extraction, generate the training manifest:

```powershell
python -m detection.ai.prepare_defacto_copymove `
  --images-root D:\downloads\copymove_img `
  --annotations-root D:\downloads\copymove_annotations `
  --coco-root D:\downloads `
  --source-list training_data\defacto\missing_coco_sources.csv `
  --output training_data\defacto\copymove_manifest.csv
```

The manifest builder reads the saved source-ID CSV and directly checks the
listed image and `probe_mask` paths. It does not reopen or rescan the 18,194
graph JSON files.

For this copy-move-only dataset, train its two supported classes:

```powershell
python -m detection.ai.train `
  --manifest training_data\defacto\copymove_manifest.csv `
  --data-root . `
  --output-dir trained_models\doctored-image `
  --device cuda `
  --classes original copy_move
```

That checkpoint can classify original vs copy-move and localize copy-move
regions. It cannot classify splicing until splicing examples are added and a
three-class model is trained.

## 3. Create splits and train

Run from `image_forgery_detection/` with `.venv-ml` active:

```powershell
python -m detection.ai.prepare_splits training_data/defacto/manifest.csv `
  --output training_data/defacto/manifest.split.csv

python -m detection.ai.train `
  --manifest training_data/defacto/manifest.split.csv `
  --data-root training_data/defacto `
  --output-dir trained_models/doctored-image `
  --device cuda `
  --epochs 30 `
  --batch-size 4 `
  --image-size 384
```

Lower `--batch-size` or `--image-size` if the GPU runs out of memory. The
trainer selects checkpoints using validation classification and mask F1,
calibrates class scores and the mask threshold on validation data, then evaluates
the held-out test split once. Inspect `trained_models/doctored-image/metrics.json`
before enabling the checkpoint. Its test metrics are necessary evidence; this
pipeline does not guarantee accuracy just because training completed.

The default Django model path already matches the training output. To use a
different location, set `FORGERY_MODEL_PATH` to the checkpoint path and
`FORGERY_MODEL_DEVICE` to `cuda`, `cpu`, or `auto`, then restart Django. The
application shows an inconclusive result if the checkpoint is missing or cannot
be loaded. Confidence is a temperature-calibrated model class score, not a
probability of truth. A forgery type or localization overlay is shown only when
the model produces the corresponding output.

Never commit the dataset or trained checkpoint. This repository ignores
`training_data/`, `trained_models/`, and `*.pt`.

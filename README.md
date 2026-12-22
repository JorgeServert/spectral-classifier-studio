# Miyan's Lab Spectral Classifier Studio

A visual, step-by-step tool for classifying spectra (built for Raman, but works for any 1-D spectra).
You upload spectra, drag them into classes, preprocess them, explore them with PCA, PLS-DA, LDA and t-SNE,
choose features, train and tune machine-learning classifiers, and download the results as a Word or Excel report.

- **Frontend:** React + Plotly (in `frontend/`)
- **Backend:** Python with FastAPI, scikit-learn, SciPy, python-docx and openpyxl (in `backend/`)
- Everything runs on your own computer. Your data is never uploaded anywhere else.

## Walkthrough video



https://github.com/user-attachments/assets/b0d8574f-ed68-4d8d-bcc7-0ca8721cf94a


A 3½-minute tour of the whole workflow, without sound. A full-quality (1080p) copy is in
[`docs/Spectral_Classifier_Studio_walkthrough.mp4`](docs/Spectral_Classifier_Studio_walkthrough.mp4).

## Quick start

The project has two ready-to-use folders, one per system. Each holds a complete copy of the app and a short
"How to start" note, so you can also copy or send the folder on its own:

- **`Mac version/`**: the app for macOS.
- **`Windows version/`**: the app for Windows (see [Windows](#windows) below).

### macOS

**Double-click `Miyan's Lab Spectral Classifier Studio`** in the `Mac version` folder in Finder (the app with the
spectrum icon; code editors such as VS Code show it as a folder instead). A loading screen opens in your browser while the app checks what it needs,
then the app itself opens. You don't need a Terminal, a code editor or anything installed beforehand.

- **First start on a computer:** if the Mac has no Python 3.10+, the app downloads its own private copy (about 25 MB).
  Then it sets up its Python environment and installs the analysis packages. This needs internet, takes a few minutes,
  uses about 550 MB of disk and happens only once. The loading screen shows the progress.
- **Requirements:** macOS 11 or newer, and internet on the first start. Nothing else.
- **Opening the app again** while it runs just brings it back in the browser.
- **To quit,** click **Quit app** at the bottom of the sidebar. If you only close the browser tab, the app stops by
  itself 30 minutes later.

**Sharing the app.** The app carries its own copy of the program, so it works on its own: send the `Mac version`
folder (in Finder, right-click it and choose **Compress**), or run `bash launcher/build_app.sh --zip`, which makes
`Miyan's Lab Spectral Classifier Studio (Mac).zip`. The other person unzips it and double-clicks the app; it can live
anywhere, for example in Applications. Because the app isn't signed with an
Apple developer certificate, macOS blocks the first opening of a downloaded copy. On macOS 15 or newer, open
**System Settings → Privacy & Security**, scroll down and click **Open Anyway**. On older versions, right-click the app,
choose **Open**, then **Open** again. This is needed only once. Rebuild the app after changing the code before you
share it again (`bash launcher/build_app.sh` rebuilds the `Mac version` folder). Inside this project the app always
runs the live project code, but copies elsewhere run the code built into them.

**Where things are kept.** Logs and, for copies outside this project, the private Python and packages are kept in
`~/Library/Application Support/Miyan's Lab Spectral Classifier Studio`. To remove the app completely, delete the app
and that folder.

### Windows

The Windows version works the same way: it uses the same loading screen and the same app in the browser, and nothing
has to be installed first. **It has not been tested on a real Windows PC yet**, so try it once yourself before you
rely on it.

- **Start it** by double-clicking `Miyan's Lab Spectral Classifier Studio.cmd` in the `Windows version` folder. The
  first start adds the app, with its icon, to the Start menu and to the Desktop.
- **Send it to a Windows user:** send the whole `Windows version` folder, zipped (in Finder, right-click it and choose
  **Compress**), or run `bash launcher/build_windows.sh --zip`, which makes
  `Miyan's Lab Spectral Classifier Studio (Windows).zip` (about 3 MB). The other person extracts it (right-click,
  **Extract All…**) and double-clicks the `.cmd` file in the extracted folder. The folder includes
  `How to start (Windows).txt`. After changing the code, run `bash launcher/build_windows.sh` to rebuild the folder.
- **First start:** a small window shows a private copy of Python downloading (about 50 MB; its checksum is checked).
  Then the loading screen installs the analysis packages (a few minutes, about 500 MB). Both happen only once and
  need internet. Later starts take a few seconds.
- **Warnings on the first start:** because the file came from the internet, Windows may show **Windows protected your
  PC** (click **More info**, then **Run anyway**) or **Do you want to run this file?** (click **Run**). Work or
  university PCs can block PowerShell scripts entirely; an administrator then has to allow it.
- **Requirements:** Windows 10 (version 1803 or newer) or Windows 11, on a 64-bit Intel, AMD or ARM PC.
- **Where things are kept:** Python, the packages and the logs are in
  `%LOCALAPPDATA%\Miyan's Lab Spectral Classifier Studio`. If something fails, a message box says what went wrong,
  and the logs are in its `runtime` folder. To remove the app, delete the program folder, that folder and the two
  shortcuts.

**Developer mode** (live reload while editing the code): run `./start.sh` in a terminal. It starts the backend on
port 8000 and the Vite dev server on http://localhost:5173. Requirements: Python 3.10+ and Node.js 18+.

To try the tool without your own data, click **Load demo dataset**. This loads 120 simulated Raman-like spectra
in 3 groups. The `sample_data/` folder holds the same spectra as files, so you can test the different upload layouts.
To regenerate it, run `backend/.venv/bin/python backend/make_sample_data.py`.

<details>
<summary>Manual start (two terminals) and single-port mode</summary>

```bash
# terminal 1 – backend
cd backend
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --port 8000 --reload

# terminal 2 – frontend
cd frontend
npm install
npm run dev          # http://localhost:5173 (proxies /api to port 8000)
```

Single port (for example on a shared lab PC): run `cd frontend && npm run build`, then start only the backend.
It serves the built app at http://localhost:8000.
</details>

## The workflow

The sidebar shows the six steps. You can jump between them at any time, and each step remembers its settings.

| Step | What you do |
|---|---|
| **1. Data & classes** | Drop files or a whole folder. Set the **number of classes** with − / +, then **drag spectra cards** between columns. Multi-select with ⌘/Ctrl-click or Shift-click, then press **1–9** to assign or **0** to unassign. You can also drop files from Finder or Explorer **straight onto a class column** to import them already labelled. **Sort automatically** works by sub-folder name, by a `class`/`label` column inside the file, or by text in the file names. **Add spectra** imports more files or replaces everything with the demo dataset. |
| **2. Preprocessing** | Start from a recipe (**Standard**, **Derivative** or **Raw**; Standard is applied by default), then switch steps on or off and click a step to adjust it: crop, cosmic-ray removal, Savitzky–Golay smoothing, baseline correction (ALS, iterative polynomial or rubberband), normalisation (SNV, vector, area, max, min–max, reference peak), derivatives and binning. A live preview shows one spectrum before and after, plus the estimated baseline and class means ± SD. |
| **3. Explore** | **PCA**, **PLS-DA**, **PCA-LDA** and **t-SNE** score plots in 2-D or 3-D, with 95% confidence ellipses, scree plot, loadings, VIP scores and a Hotelling T² vs Q outlier plot. **Lasso or box-select points** to inspect them, assign them to a class, or exclude outliers. |
| **4. Feature selection** | Three choices: **Whole spectrum**; **Compress into components** (PCA scores or PLS latent variables); or **Keep the most informative wavenumbers** (ANOVA F-test, mutual information, PLS-DA VIP, random-forest importance, recursive feature elimination, or highest variance). Under **Limit to spectral regions**, or by dragging across the plot, you can restrict the analysis to chosen ranges. |
| **5. Classification** | LDA, QDA, SVM, Random Forest, neural network (MLP), k-NN, logistic regression and PLS-DA. Each model shows its key settings; the rest (plus column scaling and the feature count) are under **More settings**, and validation under **Validation**. Every hyper-parameter has a slider over a sensible range (log-scaled where that makes sense) and a short explanation. Hover a setting and click **Tune** on up to two parameters to run a cross-validated grid search. The feature count can be tuned too. Validation options are stratified k-fold, hold-out, group k-fold (spectra from the same file stay together) and leave-one-out. Results show accuracy, balanced accuracy, F1, κ, AUC, a confusion matrix, per-class metrics, ROC curves, train vs validation scores per fold, tuning curves or heatmaps, out-of-fold predictions, a 2-D decision map and predictions for unassigned spectra. Every run is kept in **Run history** for comparison. |
| **6. Report & export** | Pick **all spectra** or **only the data points you selected** (lasso on the plot right there). Optionally choose sections, model runs and a title under the collapsible headings, then download a **Word report** (figures and tables), an **Excel workbook** (every number: data points, scores, processed spectra, metrics and predictions) or a CSV of processed spectra. |

Your **selection** (the chip in the top bar) is shared across all steps. Points you lasso in Explore are
highlighted everywhere, can be dragged into a class in step 1, and can define the report scope.

## Supported file formats

`.txt .csv .tsv .dat .asc .xy .prn .spe .xlsx .xls`. The parser detects the delimiter (comma, tab, semicolon or
spaces), decimal commas, header lines and comment lines. It recognises these layouts:

- **Two columns** (wavenumber, intensity): one spectrum per file.
- **Spectra in columns**: the first column is the wavenumber axis and every other column is a spectrum, named from the header.
- **Spectra in rows**: the first row holds the wavenumbers and each following row is a spectrum. Text columns at the start
  of each row become the spectrum name and/or the class label (headers such as `class`, `label`, `group`, `target`, `name` or `id` are recognised).
- **Raman map exports** (X, Y, wavenumber, intensity in long format): one spectrum per map position.

If the spectra use different wavenumber grids, they are interpolated onto a common axis over their shared range.

## Good practice built in

- **No information leakage.** Column scaling and supervised feature selection (ANOVA, MI, VIP, RF, RFE, PLS) are
  re-fitted inside every training fold. Preprocessing works on each spectrum on its own, so it cannot leak either.
- **Out-of-fold predictions.** Every spectrum in the predictions table was predicted by a model that never saw it.
- **Over-fitting warnings.** The tool flags a large gap between training and validation accuracy. It also warns when QDA
  is given more features than there are spectra per class.
- **Honest tuning.** With a hold-out split, tuning uses only the training part. With k-fold, the tool tells you the
  tuned score is slightly optimistic.
- **Group k-fold.** Use it when many spectra come from one sample or map, so near-duplicates never end up on both sides of a split.

## Project layout

```
Mac version/            the macOS app and its how-to note (built by launcher/build_app.sh)
Windows version/        the Windows app folder: double-click its .cmd file (built by launcher/build_windows.sh)
launcher/
  launcher.py           checks and installs what the app needs, shows the loading screen, starts the engine
  loading.html          the loading screen
  app_launch.sh         the app's entry script (copied into the .app)
  build_app.sh          builds Mac version/ (icon from icon-1024.png, drawn from icon.svg)
  windows/launch.ps1    the Windows starter: private Python, Start menu and Desktop shortcuts, then launcher.py
  windows/*.cmd         the Windows double-click file (copied into Windows version/)
  icon.ico              the Windows icon
  build_windows.sh      builds Windows version/
start.sh                developer mode (backend + Vite dev server)
docs/                   walkthrough video
backend/
  app/main.py           FastAPI endpoints
  app/io_parsers.py     file parsing (text, CSV, Excel, maps)
  app/preprocessing.py  despiking, smoothing, baselines, normalisation, derivatives
  app/analysis.py       scaling, feature selectors, PCA / PLS-DA / LDA / t-SNE
  app/models.py         classifier registry with hyper-parameter ranges, validation, tuning, metrics
  app/report.py         Word and Excel report generation (matplotlib figures)
  app/demo.py           simulated demo spectra
  tests/test_api.py     end-to-end API tests
frontend/src/
  steps/                one React view per workflow step
  components/           UI kit and Plotly wrapper
  store.js, api.js      state and backend calls
```

To add a classifier, add an entry to `MODEL_SPECS` in `backend/app/models.py` (with its hyper-parameter ranges) and a
case in `build_classifier`. The frontend builds its controls from that schema automatically.

## Tests

```bash
cd backend && .venv/bin/python -m pytest -q
```

## Troubleshooting

- **Yellow banner "The analysis engine is not running"**: the page is open but the Python side is not (for example
  after **Quit app**, or 30 minutes after the tab was closed). Open the app again. The page reconnects by itself, so
  you do not need to reload it. If you clicked **Load demo dataset** while the banner was showing, the demo loads as
  soon as the engine is up.
- **The loading screen says "The app could not start"**: the message says what is missing and what to do. Click
  **Show details** for the installer output; the full log is `runtime/launcher.log` in the app data folder (see *Where things are kept*). Fix the problem, then open the
  app again (it starts over cleanly).
- **First launch is slow**: besides the one-time installation, the first start of the engine can take 20–40 s while
  Python loads its scientific libraries. The loading screen waits for it.
- **"Port 8000/5173 is already in use"** (developer mode only): `start.sh` is probably already running in another
  terminal. Open http://localhost:5173, or stop the old copy as the message explains. The app itself picks a free port.
- **"Reconnected … data was cleared"**: the backend was restarted, and it keeps data only in memory. Load your
  spectra (or the demo) again.

## Notes

- The data lives in the backend's memory, one workspace per browser. Restarting the backend clears it. Use the
  Excel export to keep results.
- With many spectra, t-SNE, leave-one-out validation and large tuning grids can take a while. The other operations
  usually finish in under a second for a few hundred spectra.

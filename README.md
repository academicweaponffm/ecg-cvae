# Controllable ECG generation

Generate ten seconds of Lead II ECG from a heartbeat schedule with a conditional variational autoencoder. The included CPU checkpoint runs immediately after dependency installation. The public demo uses synthetic beat schedules and requires no dataset download, GPU or API key. Real ECG recordings stay local.

## Windows quick start

Use Python 3.12 with Tcl/Tk, Git and PowerShell. Clone into a folder called **signal** so the shared IntelliJ configurations match the module name.

~~~powershell
git clone https://github.com/academicweaponffm/ecg-cvae.git signal
cd signal
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Visualize.cmd
~~~

If your Python launcher uses another name, run the Python 3.12 executable directly in place of py -3.12. After setup you can also double-click Visualize.cmd. Close the plot window to finish.

## macOS and Linux

~~~bash
git clone https://github.com/academicweaponffm/ecg-cvae.git signal
cd signal
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python generate.py --window
~~~

For a standalone window install Tk support for your Python distribution (often python3-tk on Linux). For a machine without a display use --no-show instead.

## IntelliJ IDEA

Open the signal directory with the Python plugin enabled. Select the local .venv interpreter for the signal module. Choose **ECG - Visualize (window)** for a standalone Matplotlib window or **ECG - Train and visualize** for a new experiment. Use Run. If a configuration is missing, reopen the project and confirm that the Python module is named signal. You can also run generate.py directly with --show to use the IDE's configured plotting backend.

## Experiments

From the project directory with the virtual environment active, run any of the following. On Windows you can replace python with .\.venv\Scripts\python.exe.

~~~bash
python generate.py --no-show
python generate.py --window --seed 42 --rr-ms 810 750 680 720 810 920 975 890 780 700 760 850
python tests/check_intellij.py -v
~~~

- **generate.py** writes outputs/synthetic.png and outputs/synthetic.csv on a fresh clone. After local data preparation it compares a held-out real waveform, its timing mask, a synthetic irregular trace and a regular control. Open outputs/ecg_demo.png, outputs/ecg_demo.csv and outputs/generation_metrics.json. A custom rhythm writes outputs/custom_ecg.png and outputs/custom_ecg.csv. Repeating a demo replaces those exports.
- **Custom timing** starts at 500 ms. Each supplied RR interval (300–2000 ms) adds one more beat. Include enough intervals to fill ten seconds. Requested times map to an 8 ms sampling grid. Edit RR_MS and SEED near the top of generate.py or use the command line.
- **autoencoder.py** trains on 984 recordings, selects the checkpoint using 123 validation recordings and evaluates timing on 124 test recordings. Each run stores its dataset snapshot, model, loss plot and ECG results under runs/<timestamp>/. Use python generate.py --root runs/YOUR_RUN_FOLDER --window to revisit it. The default demo always loads outputs/model.pt.
- **tests/check_intellij.py** checks the shared run configurations, model loading, waveform shape, plot exports and timing evaluation. It does not launch IntelliJ.

## How it works

The encoder sees a real waveform and four timing channels (R-peak markers, a relative RR variation flag and distances to adjacent peaks). The decoder combines those channels with eight sampled latent values. Training uses weighted waveform error plus 0.002 times the KL penalty. Generation bypasses the encoder.

The reference run matched 1,564 of 1,565 requested peaks within ±80 ms using XQRS. This measures timing adherence. It does not establish clinical realism or diagnostic validity. For research and education only.

## Optional preprocessing from the original archive

For training or a real-data comparison, download the public dataset once (2.3 GB). Allow at least 4 GB of free space. Only the matching records are extracted. Run these commands from the repository root with the virtual environment active.

~~~bash
python prepare.py --download
python generate.py --no-show
python autoencoder.py --epochs 20
~~~

For a short training check, use python autoencoder.py --epochs 1 --no-show. To rebuild from an existing archive, use the [official PhysioNet v1.0.0 ZIP](https://physionet.org/content/ecg-arrhythmia/get-zip/1.0.0/). Use a separate working folder to preserve the reference dataset.

~~~bash
python utilities/extract_sa.py /path/to/physionet.zip --out rebuild
python prepare.py --root rebuild
python autoencoder.py --root rebuild --epochs 20 --no-show
~~~

The extraction script selects records containing code 427393009. Preprocessing keeps records with only this diagnosis, selects Lead II, filters at 0.5–40 Hz, detects QRS locations and resamples from 500 to 125 Hz. Three recordings fail the peak-count or spacing checks. The repository excludes raw and prepared recordings, subject headers and record IDs.

## Data attribution

Zheng, J., Guo, H., and Chu, H. (2022). [A large scale 12-lead electrocardiogram database for arrhythmia study (version 1.0.0)](https://doi.org/10.13026/wgex-er52). PhysioNet. [Dataset and access terms](https://physionet.org/content/ecg-arrhythmia/1.0.0/). [Original paper](https://doi.org/10.1038/s41598-020-59821-7).

The included checkpoint was trained using this dataset. The locally derived Lead II subset, timing annotations and record split originate from the dataset under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [the dataset license](data/LICENSE.txt). Changes include the selection, filtering, resampling, automatic peak detection and splitting described above. No endorsement is implied. The data license refers to the source dataset.

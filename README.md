# Wind turbine power prediction on open SCADA data
The final project at AI Intermediate course ReDI School Copenhagen.


## Data
We agreed to use the Kelmarsh data - dataset from a real UK wind farm, widely used as a benchmark for wind power forecasting and turbine anomaly detection, - although it exists in several versions:
- The original Kelmarsh dataset 
The original data is an open SCADA (supervisory control and data acquisition), it's the operator's raw, higher-resolution, higher-dimensional data. 
- The Zenodo dataset 
This data is a curated, public, 10-minute release derived from Kelmarsh's original SCADA, it's aggregated, renamed, subsetted, and partly flagged data.
- Cleaned data 
This data is a result of running the code of this repo
https://github.com/kwwaleszczynski-del/wind-power-curve-kelmarsh/tree/main
It's data of normal operation, it's cleaned from downtime, curtailment and outlier rows.

### Original data
Data comes from the Kelmarsh wind farm in Northamptonshire, UK (12.3 MW in total), and covers six Senvion MM92 turbines of the same type (2.05 MW each). 
It was released by Cubico Sustainable Investments under the CC-BY-4.0 license, so we have to cite it in our results:
Plumley, C., & Takeuchi, R. (2025). Kelmarsh wind farm data [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.16807551

The core contents are:
- 10-minute SCADA time series, grouped by year from 2016 to the end of 2024 (earlier versions of the dataset end in mid-2021).
- Events/alarms data — roughly 3,000–6,000 events per turbine, capturing alarms and operational changes such as wind dropping below minimum operating speed.
- Static metadata — turbine coordinates, rated power, rotor diameter, hub height, plus a KMZ file for visualization in Google Earth.
- Supporting meter data — site substation/PMU and fiscal/grid meter readings where available.

Each turbine has around 298 time-series signals, including wind speed, power output, rotor speed, temperature, and other operational parameters. Not all signals are available across the entire period.

### Cleaned data
For our project we agreed to use the preprocessed Zenodo dataset or cleaned dataset.

Link to the Zenodo dataset:
https://zenodo.org/records/5841834

Link to cleaned data on Iuliia's Google Drive:
https://drive.google.com/drive/folders/1XbE3b0RjjDCc3cDbSxDAWFdj8JBQByYy?usp=sharing


## The modelling task
The modelling task is to predict next 10-minutes-interval wind power production (output) at Turbine 2.
It's a supervised time-series forecasting problem: the model receives a look-back window of past observations and predicts future values.


## The target variable
The target is Power in Kw produced over 10-minutes interval at Turbine 2.


## Data splitting
As the data is time-series strong boundaries of train, validation, test set are used:
- train on years up to 2022 (including)
- validate on 2023
- test on 2024


## Metrics
Metric to evaluate quality of the model is MAE (mean absolute error) - the average size of the difference between predicted and actual values.


## Our rules
- We work in our own branches and merge them through pull requests when ready to share, we do not work directly on the `main` branch.
- We don't modify files created by another person; we create our own version instead.
- Shared files (`README.md`, `requirements.txt`, `.gitignore`) can be edited by anyone, but announce it in the slack group first.
- We always work inside the virtual environment.
Thus always activate the virtual environment `.venv_wind_energy/`, if you write jupiter notebook select `.venv_wind_energy/` as a kernel (**Select Kernel → Python Environments → .venv_wind_energy**)

Training environment (`.venv_wind_energy/`, Python **3.11.9**): catboost **1.2.10**, lightgbm **4.7.0**, mlflow **3.18.0**, polars **2.2.0**, pandas **3.1.1**, numpy **2.4.6**, scikit-learn **1.9.1**, shap **0.51.0**, python-json-logger **4.2.0**.
- We record exact library versions in `requirements.txt`. 
After installing a new library, run `pip freeze > requirements.txt` (and announce it in the slack group, since it's a shared file).
- We never commit to github `.venv_wind_energy/`, datasets or logs.
- If two people need to change the same logic, we agree on who does it in the slack group before starting.


## Repo Structure

```
wind_energy_prediction/
├── data/                  # datasets (not committed to github)
│   ├── raw/               # original downloaded data
│   └── prep/              # prepared for modelling data
├── logs/                  # running logs (not committed to github)
├── models/                # saved trained models
├── results/               # plots, metrics, reports
├── src/                   # production pipeline
├── experiments/           # archived experiments (not production)
├── notes_deepali.md       # personal notes
├── notes_iuliia.md        # personal notes
├── notes_nazifa.md        # personal notes
├── .gitignore             # list of files that are not commited to github
├── LICENSE                # mit license (do not change this file)
├── README.md              # information about the project
├── README_EXPERIMENTS.md  # experiment log E01–E15
├── eda_results.ipynb      # presentation notebook
└── requirements.txt       # exact library versions that installed into the virtual environment
```



## First-time-only the repo setup
Do the following setup steps to start working on the project

**1. Accept the GitHub invitation**

If you've already shared url to your github page, check your email or open the repository link and accept the collaborator invitation.

**2. Install the tools**
I think you have these, but just in case it's needed that the following should be installed on your laptop:
- Git
- VS Code or Cursor
- Python

**3. Clone the repository**
Go to VS Code or Cursor, open the folder on your laptop you want to place the project in (**File → Open Folder**), open the terminal in the main menu (**Terminal → New Terminal**) or using commands (```Ctrl + `` ``` or ```Cmd + `` ```).
Add this command to the terminal window and press enter:

```bash
git clone https://github.com/iuliia-kuznetsova/wind_energy_prediction.git
cd wind_energy_prediction
```

Then open the cloned folder itself (**File → Open Folder** → `wind_energy_prediction`), so that every new terminal starts inside the project.

**4. Tell Git who you are**
Use the same email as your GitHub account.
Add this command to the terminal window and press enter:

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

**5. Create your branch**
Let's agree on that we work in separate branches.
Correct your branch name, add this command to the terminal window and press enter:

```bash
git checkout -b name_of_your_branch
```

**6. Create the virtual environment**
Add this command to the terminal window and press enter:

```bash
# for Windows
python -m venv .venv_wind_energy

# for macOS/Linux
python3 -m venv .venv_wind_energy
```

**7. Activate the virtual environment**
Add this command to the terminal window and press enter:

```bash
# for Windows
.venv_wind_energy\Scripts\activate

# for macOS/Linux
source .venv_wind_energy/bin/activate
```

You should now see `(.venv_wind_energy)` in your terminal.

If Windows PowerShell says that running scripts is disabled, run this once and then activate again:

```bash
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**8. Install dependencies**
Install needed libraries:

```bash
pip install -r requirements.txt
```

**9. Turn on automatic removal of notebook outputs**
This makes Git ignore the outputs of `.ipynb` notebooks when you commit, so we don't push big or conflicting outputs.
Add this command to the terminal window and press enter:

```bash
nbstripout --install
```




## Every time you start working
Do the following steps every time you open VS Code to work on the project

**1. Open the project folder** in VS Code or Cursor.

**2. Activate the virtual environment**
Open the terminal in the main menu (**Terminal → New Terminal**) or using commands (```Ctrl + `` ``` or ```Cmd + `` ```).
Add this command to the terminal window and press enter:

```bash
# Windows
.venv_wind_energy\Scripts\activate

# macOS/Linux
source .venv_wind_energy/bin/activate
```

**3. Update main**
Check for updates in the main branch:

```bash
git checkout main
git pull origin main
```

**4. Go back to your branch and bring in the updates**
Correct your branch name, add this command to the terminal window and press enter:

```bash
git checkout name_of_your_branch
git merge main
```

**5. If `requirements.txt` changed, reinstall dependencies:**

```bash
pip install -r requirements.txt
```

Now you are ready to do everything you want on your branch. 
But don't edit files created by someone else. Create your own version instead, such as `eda_iuliia.ipynb`.




## Every time you finish working on your part of the project
If you've already finish your part of the project (or want to share intermediate results with others) and want to merge your branch into the main branch do the following steps.
Note that it's not needed to merge every day and so on, just at times you are ready to share your part with others.

**1. Check what changed**
Open the terminal in the main menu (**Terminal → New Terminal**) or using commands (```Ctrl + `` ``` or ```Cmd + `` ```).
Add this command to the terminal window and press enter:

```bash
git status
```

**2. Stage and commit**
Change description, add this command to the terminal window and press enter

```bash
git add .
git commit -m "Short description of what you did"
```

**3. Bring in the latest main**
Someone may have merged their work while you were working. Get it into your branch before pushing, so that conflicts (if any) are solved on your laptop and not in the pull request:

```bash
git pull origin main
```

**4. Push your branch**
Change to the name of your branch, add this command to the terminal window and press enter:

```bash
git push -u origin name_of_your_branch
```

The first push may open a browser asking you to sign in to GitHub. Approve it.

**5. Open a pull request**
The terminal prints a link after pushing. Open it, click **Create pull request**, and ask one teammate to review.

**6. Merge into main**
After review, click **Merge pull request → Confirm merge** on GitHub (use this button, not **Squash and merge**). Then click **Delete branch**.

**7. Update your local main and start a new branch**
Now you merged your previous branch into the main and have to create your new branch (from main) 
in order to proceed on working with your part of the project.
Correct the old and the new names of your branch, add this command to the terminal window and press enter:

```bash
git checkout main
git pull origin main
git branch -d name_of_your_old_branch
git checkout -b new_name_of_the_branch
```


## Quick reference

| Task | Command |
| :-- | :-- |
| Activate environment (Windows) | `.venv_wind_energy\Scripts\activate` |
| Activate environment (macOS/Linux) | `source .venv_wind_energy/bin/activate` |
| Update main | `git checkout main` then `git pull origin main` |
| Bring latest main into your branch | `git pull origin main` |
| Create branch | `git checkout -b branch-name` |
| Check changes | `git status` |
| Stage everything | `git add .` |
| Commit | `git commit -m "message"` |
| Push first time | `git push -u origin branch-name` |
| Push later | `git push` |
| Switch to main | `git checkout main` |
| Delete local branch | `git branch -d branch-name` |

## MLFlow UI

To run MLFlow correctly:
```bash
Get-NetTCPConnection -LocalPort 5000 -State Listen -ErrorAction SilentlyContinue |
  ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }

Set-Location "C:\Users\iulii\Documents\Pet Projects\wind_energy_prediction\wind_energy_prediction"
.\tools\mlflow_ui.ps1
```
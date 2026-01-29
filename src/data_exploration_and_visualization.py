import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =========================================================
# PATHS
# =========================================================

BASE = Path("data/fnirs_data")
HEALTHY = BASE / "StroopTest_Healthy"
DEPRESSED = BASE / "StroopTest_Depression"

RESULTS = Path("results")
PLOTS = RESULTS / "plots"

RESULTS.mkdir(exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)

OFFSET = 3e-7

# =========================================================
# SUBJECT LIST
# =========================================================

subjects = []

for p in HEALTHY.glob("sub_*"):
    subjects.append((p.name,"healthy",p))

for p in DEPRESSED.glob("sub_*"):
    subjects.append((p.name,"depression",p))

subjects = sorted(subjects)

print("\nTotal folders found:",len(subjects))

# =========================================================
# DATA COLLECTION
# =========================================================

rows = []
failed = []
channel_sets = []

print("\nReading subjects...\n")

for name,group,folder in subjects:

    print("Processing:",name)

    try:

        raw = mne.io.read_raw_nirx(folder, preload=True, verbose=False)
        sfreq = raw.info["sfreq"]

        # RAW
        raw_data = raw.get_data()
        times = raw.times

        outdir = PLOTS / name
        outdir.mkdir(exist_ok=True)

        plt.figure(figsize=(14,4))
        for i in range(raw_data.shape[0]):
            plt.plot(times, raw_data[i])
        plt.title(f"{name} RAW Intensity")
        plt.xlabel("Time (s)")
        plt.ylabel("Intensity")
        plt.tight_layout()
        plt.savefig(outdir/"raw.png",dpi=200)
        plt.close()

        # Optical Density
        od = mne.preprocessing.nirs.optical_density(raw)

        plt.figure(figsize=(14,4))
        for i in range(od.get_data().shape[0]):
            plt.plot(times, od.get_data()[i])
        plt.title(f"{name} Optical Density")
        plt.xlabel("Time (s)")
        plt.ylabel("OD")
        plt.tight_layout()
        plt.savefig(outdir/"od.png",dpi=200)
        plt.close()

        # HbO
        hbo = mne.preprocessing.nirs.beer_lambert_law(od)
        hbo.pick("hbo")

        data = hbo.get_data()
        chs = hbo.ch_names

        channel_sets.append(set(chs))

        # HbO all stacked
        plt.figure(figsize=(15,6))
        for i in range(data.shape[0]):
            plt.plot(times, data[i]+i*OFFSET,label=chs[i])
        plt.title(f"{name} HbO ALL Channels")
        plt.xlabel("Time (s)")
        plt.ylabel("HbO (offset)")
        plt.yticks([])
        plt.legend(ncol=6,fontsize=6)
        plt.tight_layout()
        plt.savefig(outdir/"hbo_all.png",dpi=200)
        plt.close()

        # Metadata
        anns = sorted(list(set(raw.annotations.description)))

        rows.append({
            "subject":name,
            "group":group,
            "sfreq":sfreq,
            "channels":len(chs),
            "annotations":",".join([str(a) for a in anns])
        })

    except Exception as e:
        print("Skipped",name,e)
        failed.append([name,str(e)])

# =========================================================
# SAVE SUMMARY
# =========================================================

df = pd.DataFrame(rows)
df.to_csv(RESULTS/"dataset_summary.csv",index=False)

pd.DataFrame(failed,columns=["subject","reason"]).to_csv(
    RESULTS/"failed_subjects.csv",index=False)

print("\nSaved dataset_summary.csv")
print("Saved failed_subjects.csv")

# =========================================================
# COMMON CHANNELS
# =========================================================

COMMON = sorted(set.intersection(*channel_sets))

with open(RESULTS/"common_channels.txt","w") as f:
    for ch in COMMON:
        f.write(ch+"\n")

print("\nCommon HbO channels:",len(COMMON))
print(COMMON)

# =========================================================
# COMMON CHANNEL STACKED PLOTS
# =========================================================

for name,group,folder in subjects:

    try:
        raw = mne.io.read_raw_nirx(folder, preload=True, verbose=False)
        od = mne.preprocessing.nirs.optical_density(raw)
        hbo = mne.preprocessing.nirs.beer_lambert_law(od)
        hbo.pick("hbo")
        hbo.pick(COMMON)

        data = hbo.get_data()
        times = hbo.times
        chs = hbo.ch_names

        outdir = PLOTS / name

        plt.figure(figsize=(15,6))
        for i in range(data.shape[0]):
            plt.plot(times, data[i]+i*OFFSET,label=chs[i])

        plt.title(f"{name} HbO COMMON Channels")
        plt.xlabel("Time (s)")
        plt.ylabel("HbO (offset)")
        plt.yticks([])
        plt.legend(ncol=5,fontsize=8)
        plt.tight_layout()
        plt.savefig(outdir/"hbo_common.png",dpi=200)
        plt.close()

    except:
        pass

print("\n========== EXPLORATION COMPLETE ==========")

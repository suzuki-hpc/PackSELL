import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
sns.set_theme(style="ticks")
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica']

def combine_all_files_in(directory):
	files = [f for f in os.listdir(directory) if f.endswith(".csv")]
	df = pd.DataFrame()
	for f in files:
		_df = pd.read_csv(directory+"/"+f, header=0)
		df = pd.concat([df, _df])
	df = df.sort_values(["matrix", "method"]).reset_index(drop=True)
	return df

df = combine_all_files_in("../f3r")

base64 = df[df.method.eq("fp64-f3r")].copy().set_index("matrix")
base16 = df[df.method.eq("fp16-f3r")].copy().set_index("matrix")
df["speedup/64"] = df.apply(
	lambda row: 0 if row["implres"] >= 1.e9
	else base64.loc[row["matrix"], "elapsed"] / row["elapsed"], axis=1)
df["speedup/16"] = df.apply(
	lambda row: 0 if row["implres"] >= 1.e9 
	else base16.loc[row["matrix"], "elapsed"] / row["elapsed"], axis=1)

fig, ax = plt.subplots(1,2,figsize=(4,2.8), width_ratios=[9,4], sharey=True)
fig.subplots_adjust(wspace=0.05)

select = df.method.eq("fp16-f3r") | df.method.eq("packsell-f3r")
sns.lineplot(df[select], x="speedup/16", y="speedup/64", hue="matrix",
						 palette=["gray"], lw=0.5, ls="--", ax=ax[0], legend=False, zorder=1)
sns.scatterplot(df[df.method.eq("fp16-f3r")], x="speedup/16", y="speedup/64", marker="X", alpha=0.8,
                edgecolor="black", linewidth=0.4, color="#6BD7D7", ax=ax[0], label="FP16-F3R", zorder=2)
sns.scatterplot(df[df.method.eq("packsell-f3r")], x="speedup/16", y="speedup/64", marker="s", alpha=0.8,
                edgecolor="black", linewidth=0.4, color="#D73037", ax=ax[0], label="PackSELL-F3R", zorder=3)
ax[0].grid(True)
ax[0].set_xlabel("Speedup over FP16-F3R")
ax[0].set_ylabel("Speedup over FP64-F3R")
ax[0].legend(fancybox=False, edgecolor="black", handletextpad=0.2, handlelength=1.5)

sns.boxplot(df[~df.method.eq("fp64-f3r")], x="method", y="speedup/64", hue="method",
						order=["gmres", "fp16-f3r", "packsell-f3r"],
						hue_order=["gmres", "fp16-f3r", "packsell-f3r"],
						palette=["tab:gray", "#6BD7D7", "#D73037"], ax=ax[1], legend=False)
ax[1].grid(True)
ax[1].set_xticks([0, 1, 2])
ax[1].set_xticklabels(["GMRES", "FP16-F3R", "PackSELL\n-F3R"], rotation=50)
ax[1].set_xlabel("")

# plt.show()
plt.savefig("f3r.pdf", bbox_inches="tight")
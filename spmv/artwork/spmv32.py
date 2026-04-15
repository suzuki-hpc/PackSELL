import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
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
	df = df.sort_values(["matrix", "method", "D"]).reset_index(drop=True)
	return df

df = combine_all_files_in("../spmv32")
df["D"] = df["D"].astype(str)

cusell32 = df[df.method.eq("cusell32")].copy().set_index("matrix")
df["speedup"] = df.apply(lambda row: cusell32.loc[row["matrix"], "elapsed"] / row["elapsed"], axis=1)

# print(df.to_string())
fig = plt.figure(figsize=(10,4.8))
gs = fig.add_gridspec(2, 2, width_ratios=[15, 2])
ax = []
ax.append(fig.add_subplot(gs[0, 0]))
ax.append(fig.add_subplot(gs[0, 1], sharey=ax[0]))
ax.append(fig.add_subplot(gs[1, 0], sharex=ax[0]))
ax[0].yaxis.set_major_locator(ticker.MultipleLocator(0.5))
ax[1].tick_params(labelleft=False)
for a in ax:
	a.grid(axis="y")
fig.subplots_adjust(wspace=0.05)

sns.boxenplot(df[df.method.eq("pack32")], x="D", y="speedup", ax=ax[0], color="#D73037")
cuda = df.method.eq("cusell1632") | df.method.eq("cusellbf1632")
sns.boxenplot(df[cuda], x="method", y="speedup", hue="method", ax=ax[1], 
							palette=["#6BD7D7", "tab:purple"], linecolor="black")
ax[0].set_ylim(bottom=0)
ax[0].set_xticks([i for i in range(0, len(ax[0].get_xticklabels()))])
ax[0].set_xticklabels(ax[0].get_xticklabels())
ax[1].set_xticks([0, 1])
ax[1].set_xticklabels(["FP16", "BF16"])
ax[1].set_xlabel("")
ax[0].set_ylabel("Speedup over FP32")
xmin, xmax = ax[0].get_xlim()

t3dh_e = df[df.matrix.eq("t3dh_e")]
df_ = df[~df.matrix.eq("t3dh_e")]

def comp_mean_ci(key):
	error = df_[df_.method.eq(key)]["error"]
	mean = error[np.isfinite(error)].mean()
	bs = sns.algorithms.bootstrap(error, func=np.mean)
	ci = np.percentile(bs, [2.5, 97.5])
	return mean, ci
mean32, ci32 = comp_mean_ci("cusell32")
mean16, ci16 = comp_mean_ci("cusell1632")
meanbf, cibf = comp_mean_ci("cusellbf1632")

sns.lineplot(df_[df_.method.eq("pack32")], x="D", y="error", marker="o", markers=True, ax=ax[2],
			 color="#D73037", markeredgecolor="black", markeredgewidth=0.6, label=f"PackSELL")
ax[2].axhline(mean32, linestyle="-.", color="tab:green", label=f"FP32")
ax[2].fill_between(ax[2].get_xlim(), ci32[0], ci32[1], color="tab:green", alpha=0.2)
ax[2].axhline(mean16, linestyle="-.", color="#4E9E9E", label=f"FP16")
ax[2].fill_between(ax[2].get_xlim(), ci16[0], ci16[1], color="#4E9E9E", alpha=0.2)
ax[2].axhline(meanbf, linestyle="-.", color="tab:purple", label=f"BF16")
ax[2].fill_between(ax[2].get_xlim(), cibf[0], cibf[1], color="tab:purple", alpha=0.2)

ax[2].legend(fancybox=False, ncol=2, edgecolor="black", columnspacing=1, framealpha=1., loc="lower right", bbox_to_anchor=(1,0.08))
ax[2].set_yscale("log")
ax[2].set_xlim(xmin, xmax)

ax[2].set_xlabel("Number of bits used for deltas, $D$")
ax[2].set_ylabel("Backward error")

ax[0].label_outer()

# plt.show()
plt.savefig("spmv32.pdf", bbox_inches="tight")
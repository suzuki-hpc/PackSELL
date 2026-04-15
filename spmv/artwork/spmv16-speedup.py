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
	stats = pd.read_csv("stats.csv").set_index("matrix")
	df["rsd"] = df.apply(lambda row: stats.loc[row["matrix"], "cv_nnz"], axis=1)
	return df

df = combine_all_files_in("../spmv16")

def select_bsr(df):
	_block = df[
		df.method.eq("cubsr2-16") | df.method.eq("cubsr4-16")
  ].copy()
	_df = df[
		~df.method.eq("cubsr2-16") & ~df.method.eq("cubsr4-16")
	].copy()
	_block = _block.loc[_block.groupby("matrix")["flops"].idxmax()]
	_block["method"] = "cubsr16"
	return pd.concat([_df, _block]).sort_values(["matrix", "method", "D"]).reset_index(drop=True)
df = select_bsr(df)
del select_bsr

cusell16 = df[df.method.eq("cusell16")].copy().set_index("matrix")
cucsr16 = df[df.method.eq("cucsr16")].copy().set_index("matrix")
df["speedup/cusell"] = df.apply(lambda row: cusell16.loc[row["matrix"], "elapsed"] / row["elapsed"], axis=1)
df["speedup/cucsr"] = df.apply(lambda row: cucsr16.loc[row["matrix"], "elapsed"] / row["elapsed"], axis=1)

fig, ax = plt.subplots(2,2,figsize=(7, 3.5), sharex="col", sharey="row", width_ratios=(8,1))
fig.subplots_adjust(wspace=0.05)
# _table = fp16[fp16.matrix.isin(sell_data) & fp16.method.eq("halfish32-16")]
# _table = fp16[fp16.matrix.isin(sell_suited) & fp16.method.eq("halfish32-16")]
_table = df[df.method.eq("pack16")]
table1 = _table[["matrix", "method", "nnzs", "speedup/cusell"]].copy()
table2 = _table[["matrix", "method", "nnzs", "speedup/cucsr"]].copy()
table1.rename(columns={'speedup/cusell': 'speedup'}, inplace=True)
table1["from"] = "cusell"
table2.rename(columns={'speedup/cucsr': 'speedup'}, inplace=True)
table2["from"] = "cucsr"

sns.scatterplot(table1, x="nnzs", y="speedup", s=20,
            	color="#6BD7D7", edgecolor="black", linewidth=0.3, ax=ax[0][0], legend=False)
sns.scatterplot(table2, x="nnzs", y="speedup", s=20,
            	color="#6BD7D7", edgecolor="black", linewidth=0.3, ax=ax[1][0], legend=False)

sns.boxenplot(table1, y="speedup", ax=ax[0][1], color="#6BD7D7", linecolor="black", line_kws={"color": "black"}, flier_kws={"edgecolor": "black", "linewidths": 0.6})
sns.boxenplot(table2, y="speedup", ax=ax[1][1], color="#6BD7D7", linecolor="black", line_kws={"color": "black"}, flier_kws={"edgecolor": "black", "linewidths": 0.6})
ax[0][0].set_ylabel("Speedup \nover cuSELL")
ax[1][0].set_ylabel("Speedup \nover cuCSR")

ax[0][0].set_xscale('log')
xmin, xmax = ax[0][0].get_xlim()
for a in [ax[0][0], ax[1][0]]:
	a.hlines(y=1., xmin=xmin, xmax=xmax, color="black", ls="-.")
	a.set_xlim(xmin, xmax)
	a.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
for a in ax.flatten():
	a.grid()
ax[1][0].set_yticks([1, 2, 4])
ax[1][0].set_xlabel("Number of nonzero elements")

_, max = ax[0][0].get_ylim()
ax[0][0].set_ylim(0, np.max([2, max]))
_, max = ax[1][0].get_ylim()
ax[1][0].set_ylim(0, np.max([2, max]))

# plt.show()
plt.savefig("spmv16-speedup.pdf", bbox_inches="tight")
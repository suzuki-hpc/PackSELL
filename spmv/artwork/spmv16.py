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
df["speedup/sell"] = df.apply(lambda row: cusell16.loc[row["matrix"], "elapsed"] / row["elapsed"], axis=1)
df["speedup/csr"] = df.apply(lambda row: cucsr16.loc[row["matrix"], "elapsed"] / row["elapsed"], axis=1)

df0 = df[df.rsd.eq(0)].copy()
df1 = df[~df.rsd.eq(0)].copy()
n_bins = 9
bins = [1.e-2, 1.e-1, 1.e0, 1.e1, 1.e2, 1.e3, 1.e4]
df1["bin"] = pd.cut(df1["rsd"], bins=bins)
intervals = df1["bin"].cat.categories
centers = np.sqrt(intervals.left * intervals.right)
df1["center"] = df1["bin"].map(dict(zip(df1["bin"].cat.categories, centers))).astype(float)

agg1 = df1.groupby(["method", "bin"], observed=True).agg(
    x_mid=("center", "mean"), y_med=("flops", "median"),
	y_25=("flops", lambda x: x.quantile(0.25)), y_75=("flops", lambda x: x.quantile(0.75))
).reset_index()
agg0 = df0.groupby(["method"])["flops"].quantile(0.75).reset_index()
agg0["rsd"] = 0.

horder = ["pack16", "cusell16", "cucsr16", "cucoo16", "cubsr16"]
label = ["PackSELL", "cuSELL", "cuCSR", "cuCOO", "cuBSR"]
markers = ["o", "s", "d", "^", "v"]
colors = ["tab:blue", "tab:orange", "tab:green", "tab:brown", "tab:purple"]
dic = dict(zip(horder, label))
dic_markers = dict(zip(horder, markers))
dic_colors = dict(zip(horder, colors))

fig, ax = plt.subplots(2, 2, figsize=(8, 5.), sharey=True, sharex="col", width_ratios=[1,30])
fig.subplots_adjust(wspace=0.05, hspace=0.1)

for a, d in [[ax[0][0], df0], [ax[0][1], df1]]:
	cond = d.method.eq("cucsr16") | d.method.eq("cusell16") | d.method.eq("pack16")
	sns.scatterplot(
		d[cond], x="rsd", y="flops", hue="method",
		s=25, style="method", edgecolor="black", linewidth=0.5,
		ax=a, markers=dic_markers, palette=dic_colors, alpha=0.85)
	a.grid(True)
sns.scatterplot(
	agg0, x="rsd", y="flops", hue="method", s=25,
	style="method", edgecolor="black", linewidth=0.5,
	ax=ax[1][0], markers=dic_markers, palette=dic_colors, alpha=0.85)
sns.lineplot(
	agg1, x="x_mid", y="y_75", hue="method",
  style="method", linewidth=1.5,  markersize=5,
  ax=ax[1][1], markers=dic_markers, palette=dic_colors,
	mec="black", mew=0.5, alpha=0.9)

ax[1][0].grid(True)
ax[1][1].grid(True)
# ax[1][0].legend_.remove()
# ax[1][1].legend_.remove()
# ax[0][0].legend_.remove()
ax[0][1].set_xscale('log')

ax[0][0].set_xticks([0])

ax[0][1].set_ylim(bottom = -40)
ax[1][1].set_ylim(bottom = -40)
ax[1][0].set_xlabel("")
ax[0][0].set_ylabel("GFLOPS")
ax[1][0].set_ylabel("GFLOPS")
ax[1][1].set_xticks(bins)
ax[1][1].set_xlabel("Relative standard deviation of the number of nonzeros per row (RSD)")

ha, _la = ax[0][1].get_legend_handles_labels()
la = [dic.get(l, l) for l in _la]
ax[0][1].legend(ha, la, ncol=3, handlelength=1, columnspacing=1,
    handletextpad=0.5, fancybox=False, edgecolor="black")

ha, _la = ax[1][1].get_legend_handles_labels()
la = [dic.get(l, l) for l in _la]
ax[1][1].legend(ha, la, fancybox=False, edgecolor="black",
    ncol=3, handlelength=2., columnspacing=1, handletextpad=0.5)

# plt.show()
plt.savefig("spmv16.pdf", bbox_inches="tight")
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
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

df = combine_all_files_in("../iocg")

base = df[df.method.eq("PCG")].set_index("matrix")
df["speedup"] = df.apply(
	lambda row: base.loc[row["matrix"]]["elapsed"]/row["elapsed"]
	if row["implres"] <= 1.e-9 else 0., axis=1)

def prep(inner):
	_m = df[df.inner.eq(inner)].copy()
	_r = _m[_m.method.eq("E8MY")]
	_l = _m[~_m.method.eq("E8MY")]
	_r = _r.loc[_r.groupby("matrix")["speedup"].idxmax(), :]
	return pd.concat([_l, _r]).sort_values(["matrix", "method"])
m20 = prep(20)
m50 = prep(50)
m80 = prep(80)
m20["form"] = m20.apply(lambda row: 22 - row["D"] if row["method"] == "E8MY" else 0, axis=1)
m50["form"] = m50.apply(lambda row: 22 - row["D"] if row["method"] == "E8MY" else 0, axis=1)
m80["form"] = m80.apply(lambda row: 22 - row["D"] if row["method"] == "E8MY" else 0, axis=1)

fig, ax = plt.subplots(1,3,figsize=(6,2.8),sharey=True)
fig.subplots_adjust(wspace=0.1)
# pal = ["tab:blue", "tab:orange", "tab:red", "tab:green"]
pal = ["#3C597B", "tab:green", "#D73037", "#6BD7D7"]
order=["FP64", "FP32", "FP16", "E8MY"]
sns.boxplot(m20, x="method", y="speedup", order=order, hue="method", palette=pal, ax=ax[0])
sns.boxplot(m50, x="method", y="speedup", order=order, hue="method", palette=pal, ax=ax[1])
sns.boxplot(m80, x="method", y="speedup", order=order, hue="method", palette=pal, ax=ax[2])
def set_ax(a):
	a.set_ylim(-0.1, 2.2)
	a.grid(True)
	a.set_ylabel("Speedup over FP64 CG")
	a.set_xlabel("")
	dic = {"FP64": "FP64-IO-CG", "FP32": "FP32-IO-CG", "FP16": "FP16-IO-CG", "E8MY": "E8MY-IO-CG"}
	a.set_xticks([0,1,2,3])
	la = [dic[l._text] for l in a.get_xticklabels()]
	a.set_xticklabels(la, rotation=50)
list(map(set_ax, ax))
ax[0].text(0.07, 0.95, r"$m_{\mathrm{in}}$ = 20", transform=ax[0].transAxes, ha="left", va="top", bbox=dict(facecolor="white", edgecolor="black"))
ax[1].text(0.07, 0.95, r"$m_{\mathrm{in}}$ = 50", transform=ax[1].transAxes, ha="left", va="top", bbox=dict(facecolor="white", edgecolor="black"))
ax[2].text(0.07, 0.95, r"$m_{\mathrm{in}}$ = 80", transform=ax[2].transAxes, ha="left", va="top", bbox=dict(facecolor="white", edgecolor="black"))

# plt.show()
plt.savefig("iocg.pdf", bbox_inches="tight")
import json, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = json.load(open(sys.argv[1])); P = {i["id"]:(i["x_km"],i["y_km"]) for i in d["nodes"]}
S=(0,0); D=(d["destination"]["x_km"],0); col={"highway":"#2b6cb0","state":"#718096","urban":"#c05621"}
fig,ax=plt.subplots(figsize=(10,5))
def line(p,q,a): ax.annotate("",q,p,arrowprops=dict(arrowstyle="-|>",color=col[a["road"]],lw=1.3,alpha=.8))
for k,a in d["arcs"].items(): i,j=map(int,k.split("-")); line(P[i],P[j],a)
for k,a in d["source_arcs"].items(): line(S,P[int(k)],a)
for k,a in d["dest_arcs"].items(): line(P[int(k)],D,a)
for s in d["stations"]:
    x,y=P[s["id"]]; ax.scatter(x,y,s=420,c="#f6e05e",edgecolors="k",zorder=3); ax.text(x,y,str(s["id"]),ha="center",va="center",fontsize=9,zorder=4)
    ax.text(x,y-9,f'{s["charger"]} w={s["w_h"]*60:.0f}m',fontsize=6,ha="center",color="#555")
for p,t in [(S,"S"),(D,"D")]: ax.scatter(*p,s=500,c="#68d391",edgecolors="k",zorder=3); ax.text(*p,t,ha="center",va="center",fontsize=11,weight="bold",zorder=4)
from matplotlib.lines import Line2D
ax.legend([Line2D([0],[0],color=c) for c in col.values()],list(col),loc="upper left",fontsize=8)
ax.set_xlabel("km along trip"); ax.set_ylabel("km"); ax.set_title(f'{d["name"]}: {len(P)} stations, {d["params"]["levels"]} levels')
plt.tight_layout(); plt.savefig(sys.argv[2],dpi=150)

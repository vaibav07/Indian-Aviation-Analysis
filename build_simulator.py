"""Builds otp_simulator.html: trains the project models (same setup as step 4/7), exports their weights, and embeds them
in one self-contained page, so every prediction in the browser comes from the real fitted models. Run next to clean_otp_long.csv."""
import json, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CORE = ["Air India", "Akasa Air", "Indigo", "Spicejet"]; TS = "2025-09-01"
df = pd.read_csv("clean_otp_long.csv", parse_dates=["Date"])
df = df[df.airline.isin(CORE)].sort_values(["airline", "Date"]).reset_index(drop=True)
df["roll7_prev"] = df.groupby("airline").otp.transform(lambda s: s.shift(1).rolling(7, min_periods=4).mean())
thr = df[df.Date < TS].groupby("airline").otp.quantile(.2); df["bad"] = (df.otp < df.airline.map(thr)).astype(int)
df = df.dropna(subset=["prev_otp", "roll7_prev", "load_factor"])
tr, te = df[df.Date < TS], df[df.Date >= TS]; ytr, yte = tr.bad.values, te.bad.values
CAT, NUM = ["airline", "season", "day_of_week"], ["prev_otp", "load_factor", "roll7_prev"]
pre = ColumnTransformer([("c", OneHotEncoder(), CAT), ("n", StandardScaler(), NUM)], sparse_threshold=0).fit(tr[CAT + NUM])
Xtr, Xte = pre.transform(tr[CAT + NUM]), pre.transform(te[CAT + NUM])
lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
r = np.random.default_rng(1); b, g = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
ix = np.concatenate([g, r.choice(b, len(g))])
mlp = MLPClassifier((8,), alpha=1.0, max_iter=300, random_state=1).fit(Xtr[ix], ytr[ix])
rf = RandomForestClassifier(20, max_depth=5, min_samples_leaf=20, class_weight="balanced", random_state=42).fit(Xtr, ytr)
pca = PCA(2, random_state=42).fit(Xtr)
sc = pre.named_transformers_["n"]; cats = pre.named_transformers_["c"].categories_

def trees(m):
    out = []
    for e in m.estimators_:
        t = e.tree_; v = t.value[:, 0, :]; p = v[:, 1] / v.sum(1)
        out.append({"f": t.feature.tolist(), "t": np.round(t.threshold, 4).tolist(), "l": t.children_left.tolist(), "r": t.children_right.tolist(), "p": np.round(p, 4).tolist()})
    return out
def rf_py(x):
    s = 0
    for t in trees(rf):
        n = 0
        while t["l"][n] != -1: n = t["l"][n] if x[t["f"][n]] <= t["t"][n] else t["r"][n]
        s += t["p"][n]
    return s / 20
sig = lambda z: 1 / (1 + np.exp(-z))
xs = Xte[:60]   # verify the exported maths reproduces sklearn exactly
assert np.abs(sig(xs @ lr.coef_[0] + lr.intercept_[0]) - lr.predict_proba(xs)[:, 1]).max() < 1e-9
h = np.maximum(xs @ mlp.coefs_[0] + mlp.intercepts_[0], 0)
assert np.abs(sig(h @ mlp.coefs_[1][:, 0] + mlp.intercepts_[1][0]) - mlp.predict_proba(xs)[:, 1]).max() < 1e-9
assert np.abs(np.array([rf_py(x) for x in xs]) - rf.predict_proba(xs)[:, 1]).max() < 1e-3

prev = df[["airline", "Date", "bad"]].copy(); prev["Date"] += pd.Timedelta(days=1)
pairs = df.merge(prev.rename(columns={"bad": "pb"}), on=["airline", "Date"])
car = {a: [round(x.loc[x.pb == 1, "bad"].mean(), 3), round(x.loc[x.pb == 0, "bad"].mean(), 3)] for a, x in pairs.groupby("airline")}
pb = rf.predict_proba(Xte)[:, 1]
samp = np.random.default_rng(3).choice(len(te), 350, replace=False); Z = pca.transform(Xte[samp])
M = {"airlines": cats[0].tolist(), "seasons": cats[1].tolist(), "dows": cats[2].tolist(), "mu": sc.mean_.round(3).tolist(), "sd": sc.scale_.round(3).tolist(),
     "lr": [np.round(lr.coef_[0], 4).tolist(), round(float(lr.intercept_[0]), 4)],
     "mlp": [np.round(mlp.coefs_[0], 4).tolist(), np.round(mlp.intercepts_[0], 4).tolist(), np.round(mlp.coefs_[1][:, 0], 4).tolist(), round(float(mlp.intercepts_[1][0]), 4)],
     "pca": [np.round(pca.components_, 4).tolist(), np.round(pca.mean_, 4).tolist(), np.round(pca.explained_variance_ratio_, 3).tolist()],
     "rf": trees(rf), "thr": thr.round(1).to_dict(), "med": df[df.Date < TS].groupby("airline").otp.median().round(1).to_dict(),
     "lfm": df.groupby("airline").load_factor.mean().round(1).to_dict(), "car": car,
     "pts": [[round(float(a), 2), round(float(b_), 2), int(c)] for (a, b_), c in zip(Z, yte[samp])],
     "rfauc": round(roc_auc_score(yte, pb), 3), "rff1": round(f1_score(yte, pb >= .5), 3)}

HTML = r'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Indian Airline OTP Risk Simulator</title><style>
:root{box-sizing:border-box;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px);--bg:#f2f3f4;--card:#fff;--ink:#212121;--mute:#5b6670;--line:#dde1e4;--dk:#36454f;--gd:#bf9b30;--rd:#c0392b;--gn:#2e8b57;color-scheme:light}
@media(prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#15191c;--card:#1f262b;--ink:#eceff1;--mute:#9aa5ad;--line:#33404a;--dk:#cfd8dc;--gd:#d4af37;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#15191c;--card:#1f262b;--ink:#eceff1;--mute:#9aa5ad;--line:#33404a;--dk:#cfd8dc;--gd:#d4af37;color-scheme:dark}
html{scroll-padding-top:env(safe-area-inset-top,0px)}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 Calibri,"Segoe UI",system-ui,sans-serif}
header{background:#36454f;color:#fff;padding:18px 20px}header h1{margin:0;font-size:22px}header p{margin:4px 0 0;color:#cfd8dc;font-size:13px}
nav{display:flex;gap:6px;padding:10px 20px 0;flex-wrap:wrap}nav button{border:1px solid var(--line);background:var(--card);color:var(--ink);padding:7px 14px;border-radius:8px;cursor:pointer;font:inherit}nav button.on{background:#36454f;color:#fff;border-color:#36454f}
main{padding:14px 20px 28px;display:grid;grid-template-columns:290px 1fr;gap:14px;max-width:1250px;margin:auto}@media(max-width:860px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}.card h3{margin:0 0 8px;font-size:14px;color:var(--mute);text-transform:uppercase;letter-spacing:.05em}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px}label{display:block;font-size:13px;margin:10px 0 3px;color:var(--mute)}select,input[type=range]{width:100%}select{padding:6px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--ink)}
.v{float:right;color:var(--ink);font-weight:600}.pre button,.run{border:1px solid var(--gd);background:transparent;color:var(--ink);padding:5px 10px;border-radius:7px;margin:3px 4px 0 0;cursor:pointer;font:inherit;font-size:12.5px}
.big{font-size:44px;font-weight:700;line-height:1}.bar{height:9px;border-radius:5px;background:var(--line);margin:3px 0 9px;overflow:hidden}.bar i{display:block;height:100%}
.row{display:flex;justify-content:space-between;font-size:13px}svg{width:100%;height:auto}svg text{fill:var(--mute);font-size:10px}.tag{display:inline-block;padding:3px 10px;border-radius:12px;color:#fff;font-size:13px;font-weight:600}
table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right}td:first-child,th:first-child{text-align:left}.hide{display:none}.note{font-size:12.5px;color:var(--mute)}
</style></head><body><header><h1>✈ Indian Airline OTP Risk Simulator</h1><p>Set today’s conditions and see how three trained models, plus a Markov spell simulator, judge the risk of a “bad OTP day”. BITS Pilani Dubai · MAC F312</p></header>
<nav><button class="on" data-t="sim">Simulator</button><button data-t="score">Model scorecard</button><button data-t="about">Method notes</button></nav>
<main id="sim"><div class="card"><h3>Scenario</h3><div class="pre" id="pre"></div>
<label>Airline</label><select id="air"></select><label>Season</label><select id="sea"></select><label>Day of week</label><select id="dow"></select>
<label>Prior-day OTP <span class="v" id="o1"></span></label><input type="range" id="prev" min="0" max="100" step="0.5">
<label>7-day average OTP <span class="v" id="o2"></span></label><input type="range" id="roll" min="0" max="100" step="0.5">
<label>Passenger load factor <span class="v" id="o3"></span></label><input type="range" id="lf" min="40" max="100" step="0.5">
<p class="note" id="thr"></p></div>
<div class="grid"><div class="card"><h3>Predicted risk of a bad day</h3><div class="big" id="ens"></div><div id="verdict" style="margin:6px 0 12px"></div><div id="bars"></div><p class="note" id="agree"></p></div>
<div class="card"><h3>What drives the logistic model (log-odds)</h3><svg id="drv" viewBox="0 0 420 200"></svg><p class="note">Bars right of zero raise risk, left of zero lower it. Compare recent OTP with season.</p></div>
<div class="card"><h3>Sensitivity: risk vs prior-day OTP</h3><svg id="sens" viewBox="0 0 420 220"></svg><p class="note">Dots mark your scenario. Steep curves = the models rely on this input.</p></div>
<div class="card"><h3>Does season matter? Same day, four seasons</h3><svg id="seas" viewBox="0 0 420 220"></svg><p class="note">Ensemble risk with all inputs fixed except the season.</p></div>
<div class="card"><h3>PCA map (2 components)</h3><svg id="pca" viewBox="0 0 420 240"></svg><p class="note" id="pcan"></p></div>
<div class="card"><h3>Spell simulator: next 14 days</h3><svg id="spell" viewBox="0 0 420 200"></svg><button class="run" id="go">Run 500 simulations</button><svg id="hist" viewBox="0 0 420 150"></svg><p class="note" id="spn"></p></div></div></main>
<main id="score" class="hide" style="display:block"><div class="card"><h3>Test-set scorecard (Sept 2025 – Jul 2026, bad-day class)</h3><table id="tb"></table>
<p class="note">Logistic regression, PCA and baseline rows are deterministic. Random forest and neural-network values can differ slightly between machines. The in-browser forest is a compact 20-tree, depth-5 version of the project’s 400-tree forest.</p></div></main>
<main id="about" class="hide" style="display:block"><div class="card"><h3>Method notes</h3><p>A “bad day” is a day in an airline’s own worst 20% of OTP (threshold learned on Feb 2023 – Aug 2025). Models were trained chronologically and tested on later days. Features: airline, season, day of week, prior-day OTP, 7-day average OTP and load factor.</p><p>The headline finding is that recent performance drives the prediction. Move the season selector and the risk barely changes; move prior-day OTP and it swings. The spell simulator uses each airline’s own carryover rates, P(bad | bad yesterday) and P(bad | good yesterday), in a two-state Markov chain.</p><p class="note">Associations only: the data has no delay causes. Load factor is same-day, so this is an explanatory tool, not a live forecast.</p></div></main>
<script>const M=__MODELS__,$=i=>document.getElementById(i),SG=z=>1/(1+Math.exp(-z)),CL=["#36454f","#bf9b30","#c0392b"],NM=["Logistic","Forest","Neural net"];
const lab=s=>s.replace("_","/").replace(/^./,c=>c.toUpperCase()),fill=(id,a)=>$(id).innerHTML=a.map(x=>`<option value="${x}">${lab(x)}</option>`).join("");
fill("air",M.airlines);fill("sea",M.seasons);fill("dow",M.dows);$("sea").value="monsoon";$("dow").value="Wednesday";
function enc(s){const x=Array(18).fill(0);x[M.airlines.indexOf(s.air)]=1;x[4+M.seasons.indexOf(s.sea)]=1;x[8+M.dows.indexOf(s.dow)]=1;x[15]=(s.prev-M.mu[0])/M.sd[0];x[16]=(s.lf-M.mu[1])/M.sd[1];x[17]=(s.roll-M.mu[2])/M.sd[2];return x}
const dot=(a,b)=>a.reduce((t,v,i)=>t+v*b[i],0);
function pred(s){const x=enc(s),[W1,b1,W2,b2]=M.mlp;const h=b1.map((b,j)=>Math.max(0,b+x.reduce((t,v,i)=>t+v*W1[i][j],0)));
const rf=M.rf.reduce((t,T)=>{let n=0;while(T.l[n]!=-1)n=x[T.f[n]]<=T.t[n]?T.l[n]:T.r[n];return t+T.p[n]},0)/M.rf.length;return[SG(dot(M.lr[0],x)+M.lr[1]),rf,SG(dot(W2,h)+b2)]}
const mean=a=>a.reduce((t,v)=>t+v,0)/a.length,S=()=>({air:$("air").value,sea:$("sea").value,dow:$("dow").value,prev:+$("prev").value,roll:+$("roll").value,lf:+$("lf").value});
function plot(id,xs,ser,o){const W=420,H=o.h||220,l=38,r=10,t=10,b=28,X=v=>l+(v-xs[0])/(xs[xs.length-1]-xs[0])*(W-l-r),Y=v=>H-b-v*(H-b-t);let s="";
for(let g=0;g<=4;g++){const y=Y(g/4);s+=`<line x1="${l}" x2="${W-r}" y1="${y}" y2="${y}" stroke="var(--line)"/><text x="4" y="${y+3}">${g*25}%</text>`}
xs.filter((_,i)=>i%o.step==0).forEach(v=>s+=`<text x="${X(v)-6}" y="${H-10}">${v}</text>`);
ser.forEach((q,i)=>{s+=`<polyline fill="none" stroke="${CL[i]}" stroke-width="2" points="${xs.map((v,j)=>X(v)+","+Y(q[j])).join(" ")}"/>`;if(o.mk!=null)s+=`<circle cx="${X(o.mk)}" cy="${Y(o.my[i])}" r="4.5" fill="${CL[i]}"/>`});
s+=ser.map((_,i)=>`<text x="${l+8+i*90}" y="${t+8}" style="fill:${CL[i]}">● ${o.nm[i]}</text>`).join("");$(id).innerHTML=s}
function draw(){const s=S(),p=pred(s),e=mean(p),pc=Math.round(e*100);$("o1").textContent=s.prev;$("o2").textContent=s.roll;$("o3").textContent=s.lf+"%";
$("thr").textContent=`${lab(s.air)}: a day counts as “bad” below ${M.thr[s.air]}% OTP (typical ${M.med[s.air]}%).`;$("ens").textContent=pc+"%";
$("verdict").innerHTML=pc<20?'<span class="tag" style="background:var(--gn)">Low risk</span>':pc<50?'<span class="tag" style="background:var(--gd);color:#212121">Elevated</span>':'<span class="tag" style="background:var(--rd)">High: a spell is likely</span>';
$("bars").innerHTML=p.map((v,i)=>`<div class="row"><span>${NM[i]}</span><b>${(v*100).toFixed(0)}%</b></div><div class="bar"><i style="width:${v*100}%;background:${CL[i]}"></i></div>`).join("");
const sp=Math.max(...p)-Math.min(...p);$("agree").textContent=sp<.15?"The three models agree closely.":"The models disagree here (spread "+(sp*100).toFixed(0)+" points): an unusual combination of inputs.";
const x=enc(s),c=M.lr[0],d=[["Airline",c[M.airlines.indexOf(s.air)]],["Season",c[4+M.seasons.indexOf(s.sea)]],["Day of week",c[8+M.dows.indexOf(s.dow)]],["Prior-day OTP",c[15]*x[15]],["7-day avg OTP",c[17]*x[17]],["Load factor",c[16]*x[16]]],mx=Math.max(1,...d.map(q=>Math.abs(q[1])));
$("drv").innerHTML=d.map((q,i)=>{const w=Math.abs(q[1])/mx*150,y=12+i*30;return`<text x="4" y="${y+13}">${q[0]}</text><rect x="${q[1]>=0?250:250-w}" y="${y}" width="${w}" height="18" rx="3" fill="${q[1]>=0?"var(--rd)":"var(--dk)"}"/><text x="${q[1]>=0?254+w:246-w}" y="${y+13}" text-anchor="${q[1]>=0?"start":"end"}">${q[1].toFixed(1)}</text>`}).join("")+'<line x1="250" x2="250" y1="4" y2="196" stroke="var(--mute)"/>';
const xs=[];for(let v=0;v<=100;v+=5)xs.push(v);const sw=xs.map(v=>pred({...s,prev:v}));plot("sens",xs,[0,1,2].map(i=>sw.map(q=>q[i])),{step:2,mk:s.prev,my:p,nm:NM});
const sv=M.seasons.map(q=>mean(pred({...s,sea:q})));$("seas").innerHTML=sv.map((v,i)=>{const h=v*160,x0=40+i*92;return`<rect x="${x0}" y="${190-h}" width="62" height="${h}" rx="4" fill="${M.seasons[i]==s.sea?"var(--gd)":"var(--dk)"}"/><text x="${x0+14}" y="${186-h}" style="fill:var(--ink)">${(v*100).toFixed(0)}%</text><text x="${x0+2}" y="208">${lab(M.seasons[i])}</text>`}).join("");
const [C,mu,ev]=M.pca,z=enc(s).map((v,i)=>v-mu[i]),q=[0,1].map(k=>dot(C[k],z)),P=M.pts,xa=P.map(a=>a[0]).concat(q[0]),ya=P.map(a=>a[1]).concat(q[1]),x0=Math.min(...xa),x1=Math.max(...xa),y0=Math.min(...ya),y1=Math.max(...ya),PX=v=>20+(v-x0)/(x1-x0)*380,PY=v=>220-(v-y0)/(y1-y0)*200;
$("pca").innerHTML=P.map(a=>`<circle cx="${PX(a[0])}" cy="${PY(a[1])}" r="2.6" fill="${a[2]?"var(--rd)":"var(--mute)"}" opacity=".55"/>`).join("")+`<path d="M${PX(q[0])},${PY(q[1])-9}l3,6h6l-5,4 2,7-6-4-6,4 2-7-5-4h6z" fill="var(--gd)" stroke="var(--ink)"/><text x="20" y="236">PC1 → (recent performance)</text>`;
$("pcan").textContent=`Red = real bad days, grey = good days (test period). Gold star = your scenario. PC1 holds ${(ev[0]*100).toFixed(0)}% and PC2 ${(ev[1]*100).toFixed(0)}% of the variance.`;
const [pbb,pgb]=M.car[s.air],cu=[e];for(let t=1;t<14;t++)cu.push(cu[t-1]*pbb+(1-cu[t-1])*pgb);window.cu=cu;
plot("spell",[...Array(14).keys()],[cu],{step:2,h:200,nm:["Chance of a bad day"]});
$("spn").textContent=`${lab(s.air)} carryover: ${(pbb*100).toFixed(0)}% chance of a bad day after a bad day, ${(pgb*100).toFixed(0)}% after a good day. Expected bad days in the next 14: ${cu.reduce((t,v)=>t+v,0).toFixed(1)}.`}
function sim(){const s=S(),[pbb,pgb]=M.car[s.air],p0=mean(pred(s)),h=Array(15).fill(0);for(let n=0;n<500;n++){let bad=Math.random()<p0,c=0;for(let d=0;d<14;d++){c+=bad;bad=Math.random()<(bad?pbb:pgb)}h[c]++}
const m=Math.max(...h);$("hist").innerHTML=h.map((v,i)=>`<rect x="${14+i*27}" y="${120-v/m*100}" width="22" height="${v/m*100}" rx="3" fill="var(--dk)"/><text x="${18+i*27}" y="136">${i}</text>`).join("")+'<text x="14" y="148">bad days out of the next 14 (500 simulated runs)</text>'}
function load(a,sea,prev,roll,lf){$("air").value=a;$("sea").value=sea;$("prev").value=prev;$("roll").value=roll;$("lf").value=lf;draw()}
const pr={"Normal day":()=>load("Indigo","summer",M.med.Indigo,M.med.Indigo,M.lfm.Indigo),"Bad spell under way":()=>load("Spicejet","winter_fog",45,50,M.lfm.Spicejet),"Monsoon, strong start":()=>load("Air India","monsoon",85,82,M.lfm["Air India"]),"Winter fog, Akasa":()=>load("Akasa Air","winter_fog",70,66,M.lfm["Akasa Air"])};
$("pre").innerHTML=Object.keys(pr).map(k=>`<button>${k}</button>`).join("");[...$("pre").children].forEach(b=>b.onclick=pr[b.textContent]);
["air","sea","dow","prev","roll","lf"].forEach(i=>$(i).oninput=draw);$("go").onclick=sim;pr["Normal day"]();sim();
[...document.querySelectorAll("nav button")].forEach(b=>b.onclick=()=>{document.querySelectorAll("nav button").forEach(x=>x.classList.toggle("on",x==b));["sim","score","about"].forEach(i=>$(i).style.display=i==b.dataset.t?(i=="sim"?"grid":"block"):"none")});
const R=[["Rule: bad today = bad yesterday",.708,.706,.707,"n/a"],["Logistic regression",.561,.865,.680,.914],["Logistic regression, PCA-2",.481,.837,.611,.874],["Random forest (400 trees)",.625,.803,.703,.902],["Random forest, PCA-2",.484,.730,.582,.833],["Neural network (8 neurons)",.546,.873,.672,.917],["Compact forest in this page","-","-",M.rff1,M.rfauc]];
$("tb").innerHTML="<tr><th>Model</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th></tr>"+R.map(r=>"<tr>"+r.map((v,i)=>`<td>${typeof v=="number"?v.toFixed(3):v}</td>`).join("")+"</tr>").join("")</script></body></html>'''
open("otp_simulator.html", "w", encoding="utf-8").write(HTML.replace("__MODELS__", json.dumps(M, separators=(",", ":"))))
print("built; compact forest test AUC", M["rfauc"], "F1", M["rff1"])

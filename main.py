"""Binary AdaBoost experiments. See REPORT.md for sources and conventions."""
from pathlib import Path
import csv
import hashlib
import numpy as np
import sklearn
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
ROUNDS = (1, 3, 5, 10, 20, 50, 100)
SEED = 42


def save(name, headers, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(headers.split())
        writer.writerows(rows)


def predict(X, rule):
    j, threshold, left = rule
    return np.where(X[:, j] <= threshold, left, -left)


def stump_search(X, y):
    # Sort just once per feature. Each cut assigns opposite labels to its sides.
    order = X.argsort(axis=0, kind="stable")
    values = np.take_along_axis(X, order, axis=0)
    valid = values[:-1] < values[1:]

    def best(w, prefer=None):
        signed = np.cumsum((w * y)[order], axis=0)
        # Maximizing absolute correlation minimizes weighted classification error.
        corr = 2 * signed[:-1] - signed[-1]
        score = np.where(valid, np.abs(corr), -np.inf)
        j, i = np.argwhere(score.T >= score.max() - 1e-12)[0]
        if prefer is not None:
            j0, cut, side = prefer
            error = w[predict(X, prefer) != y].sum()
            assert np.isclose(error, (w.sum()-score.max())/2)
            return prefer
        return int(j), float((values[i, j] + values[i+1, j])/2), int(np.sign(corr[i, j]) or 1)
    return best


def train(X, y, rounds, simple, ties=None):
    best = stump_search(X, y)
    w = np.ones(len(y)) / len(y)
    for t in range(1, rounds+1):
        rule = best(w, (ties or {}).get(t))
        h = predict(X, rule)
        wrong = h != y
        err = w[wrong].sum()
        if simple:  # Lecture, p. 24
            alpha = 1.
            w[wrong] *= 2
        else:  # Freund & Schapire, 1999, Fig. 1
            if err >= .5:
                break
            alpha = .5 * np.log((1-err) / max(err, 1e-15))
            w *= np.exp(-alpha*y*h)
        w /= w.sum()
        assert np.isclose(w.sum(), 1)
        yield t, rule, err, alpha
        if not simple and err == 0:
            break


def demo():
    # Read the eight grid coordinates on p. 25, ordering blue before red.
    X = np.array([[2,2],[2,3],[4,1],[5,4],[1,1],[1,4],[3,2],[4,4]])
    y = np.array([-1]*4+[1]*4)
    raw = np.ones(8, dtype=int)
    votes = np.zeros(8)
    rows = []
    for t, rule, err, alpha in train(X, y, 3, True, ties={3:(1,3.5,-1)}):
        h = predict(X, rule)
        votes += h
        raw[h != y] *= 2
        rows.append([t, "xy"[rule[0]], rule[1], rule[2], round(err, 8),
                     *raw.tolist(), int((np.where(votes>0,1,-1)==y).sum())])
        print(rows[-1])
    assert rows[0][5:13] == [1]*6+[2,2]
    assert rows[1][5:13] == [2,2,2,1,1,1,2,2]
    assert rows[-1][-1] == 7
    save("slide25.csv", "T axis threshold left_label error w1 w2 w3 w4 w5 w6 w7 w8 correct", rows)


def experiment():
    path = ROOT / "data/wdbc.data"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a"
    data = np.loadtxt(path, dtype=str, delimiter=",")
    X = data[:, 2:].astype(float)
    y = np.where(data[:, 1]=="M", 1, -1)
    assert X.shape == (569,30) and np.isfinite(X).all() and sum(y==1)==212
    a,b = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=SEED)
    save("split.csv", "row_index subset", [(i,"train" if i in a else "test") for i in range(len(y))])
    print("Train/test",len(a),len(b),"M",sum(y[a]==1),sum(y[b]==1))
    results, history = [], []
    def record(name,t,p):
        scores = [f(y[b],p) for f in (accuracy_score,precision_score,recall_score,f1_score)]
        row = [name,t,*[round(float(x),6) for x in scores],*confusion_matrix(y[b],p,labels=[-1,1]).ravel().tolist()]
        results.append(row)
        print(*row)

    for simple,name in [(True,"Simplified"),(False,"AdaBoost")]:
        votes = np.zeros(len(b))
        for t,rule,err,alpha in train(X[a],y[a],max(ROUNDS),simple):
            votes += alpha * predict(X[b],rule)
            history.append([name,t,*rule,err,alpha])
            if t in ROUNDS:
                p = np.where(votes>0,1,-1)
                if simple and t==1:
                    record("Stump",1,p)
                record(name,t,p)
    clf = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1),
                             n_estimators=max(ROUNDS),random_state=SEED)
    clf.fit(X[a],y[a])
    for t,p in enumerate(clf.staged_predict(X[b]),1):
        if t in ROUNDS:
            record("sklearn",t,p)
    assert len(results)==1+3*len(ROUNDS)
    save("metrics.csv","model T accuracy precision recall F1 TN FP FN TP",results)
    save("history.csv","model T feature_index threshold left_label error alpha",history)
    fig,ax = plt.subplots(figsize=(8,4.3),layout="constrained")
    for name,marker,color in zip(["Simplified","AdaBoost","sklearn"],"os^",["#b54d16","#006b66","#5247ab"]):
        ax.plot([str(t) for t in ROUNDS],[100*r[5] for r in results if r[0]==name],
                label=name,marker=marker,color=color)
    ax.axhline(results[0][5]*100,ls=":",color="gray",label="Stump")
    ax.set(xlabel="Số vòng học T (các mốc khảo sát)",ylabel="F1 lớp ác tính (%)")
    ax.grid(axis="y",alpha=.25)
    ax.legend(ncol=2)
    fig.savefig(OUT/"f1.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    print("NumPy",np.__version__,"sklearn",sklearn.__version__,"matplotlib",matplotlib.__version__)
    demo()
    experiment()

import sys

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from polars import col as c

from model import features, info

torch.set_num_threads(3)


def network(a, b, seed, epochs):
    torch.manual_seed(seed)
    keys = "pctr pr pctrr pfrac pctrz pctrcenter pdelta pm pctrstd lp lpr lpz lpcenter pabs aprice lpstd la lar laz hist histz histr histcenter user_logcat_views_7dr user_logcat_views_7dz user_logcat_view_share_7d user_item_views_7dr user_item_views_7dz user_item_views_7d user_item_hours_since_view price_vs_user_logcat_median_7d user_history_present tlen qlen tlenz titlefreqr item_idfreqr titlep item_idp td pd digits n qn tn numq numt numhit nummiss missing hit smiss shit recall precision exact start inside steminside ratio partial stemratio sortsim contain pos fuzzy".split()
    keys += a.columns[a.columns.index("stemratiodiff") :]
    size, y, ideal, _ = info(a)
    xs = []
    zs = []
    for k in keys:
        x = a[k].to_numpy()
        z = b[k].to_numpy()
        mu = np.nanmean(x)
        sd = np.nanstd(x) + 1e-6

        def scale(u):
            return np.nan_to_num((u - mu) / sd, nan=-2.0).clip(-5, 5)

        xs.append(scale(x))
        zs.append(scale(z))
    X = torch.from_numpy(np.array(xs, dtype=np.float32).T.copy())
    del xs
    Z = torch.from_numpy(np.array(zs, dtype=np.float32).T.copy())
    del zs
    Y = torch.tensor(y / ideal, dtype=torch.float32)
    net = nn.Sequential(
        nn.Linear(X.shape[1], 96),
        nn.BatchNorm1d(96),
        nn.SiLU(),
        nn.Dropout(0.3),
        nn.Linear(96, 32),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    ends = np.cumsum(size)

    preds = []
    for ep in range(1, epochs + 1):
        net.train()
        for batch in torch.randperm(len(size)).split(256):
            lengths = size[batch.numpy()]
            ids = np.repeat(np.arange(len(batch)), lengths)
            ix = torch.from_numpy(
                np.arange(len(ids)) + (ends[batch.numpy()] - np.cumsum(lengths))[ids]
            )
            u = net(X[ix]).flatten().clamp(-12, 12)
            denom = torch.zeros(len(batch)).index_add_(
                0, torch.from_numpy(ids), u.exp()
            )
            loss = ((denom.log()[ids] - u) * Y[ix]).sum() / len(batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            preds.append(
                torch.cat([net(xx) for xx in Z.split(16384)]).flatten().numpy()
            )
        z = np.mean(preds[-4:], axis=0)
    return z


def process(a, b, ver):
    keys = "pctr pr pctrr pfrac pctrz pctrcenter pdelta pm pctrstd lprank lpc lpcnorm pbonus prel pctrgap diffp difft factor factorT lp lpr lpz lpcenter pabs aprice lpstd la lar laz newage age1 hist histz histr histcenter phistory phistorynorm pclose histgap histuser histusernorm user_logcat_views_7dr user_logcat_views_7dz user_logcat_view_share_7d user_item_views_7dr user_item_views_7dz seenitem userseen uage price_vs_user_logcat_median_7d user_history_present tlen qlen tlenz titlefreqr item_idfreqr titlep item_idp td pd digits n qn tn numq numt numhit nummiss missing hit smiss shit recall precision exact start inside steminside ratio partial stemratio sortsim contain pos fuzzy".split()
    keys += a.columns[a.columns.index("stemratiodiff") : a.columns.index("pages")]
    keys += "idfsumnorm recallnorm fuzzynorm precisionnorm stemrationorm times1 times2 times1norm times2norm repctr qdist qrel".split()
    if ver >= 5:
        keys += "c3cos c3rare c2cos c2rare wmin c3cosnorm c3rrel c3prel c3cosrel c3rarerel c3commonrel c2cosrel c2rarerel wminrel wavgrel numextrarel nearnumrel".split()
    if ver >= 7:

        def augment(d):
            fields = {}
            for prefix in ["next", "prev"]:
                for k in [
                    "logdiff",
                    "res",
                    "dp",
                    "norm",
                    "zval",
                    "maxlogdiff",
                    "minlogdiff",
                    "minnorm",
                    "maxnorm",
                    "minres",
                    "maxres",
                    "amed",
                    "matches",
                    "abstime",
                    "rank",
                    "count",
                    "rmed",
                    "rstd",
                    "sameq",
                ]:
                    x = c(prefix + k)
                    div = (
                        0.01
                        if "diff" in k or "res" in k or k in ["amed", "rmed", "rstd"]
                        else 0.002
                        if k == "dp"
                        else 1.0
                    )
                    fields[prefix + k + "T"] = (
                        (x.abs() / div).log1p() * x.sign()
                    ).fill_null(0)
                fields[prefix + "present"] = (
                    c(prefix + "dp").is_not_null().cast(pl.Float32)
                )
                fields[prefix + "up"] = (
                    (c(prefix + "logdiff") < -0.05).fill_null(False).cast(pl.Float32)
                )
                fields[prefix + "big"] = (
                    (c(prefix + "minnorm") < -3).fill_null(False).cast(pl.Float32)
                )
            return d.with_columns(**fields), list(fields)

        a, more = augment(a)
        b, _ = augment(b)
        keys += more
    if ver >= 9:
        keys += [
            "afterrecZ",
            "aftersimZ",
            "beforerecZ",
            "beforesimZ",
            "hitsignedZ",
            "hitpriceZ",
            "hitminZ",
            "clickedsimZ",
            "clickedrecZ",
            "clickedprecZ",
            "qpdistZ",
            "qmdistZ",
            "afterprecZ",
            "beforeprecZ",
        ]
        a = a.with_columns(c(keys[-14:]).fill_null(0))
        b = b.with_columns(c(keys[-14:]).fill_null(0))
    if ver >= 10:
        keys += "mlp wtlp mp wtp mrel mage freqm mlpZ wtlpZ mpZ wtpZ mrelZ mageZ rareZ freqmZ gapmlp gapwtlp gapmlpZ gapwtlpZ gaprarelpZ gapmaxlpZ gapminlpZ gapmpZ gapwtpZ ratiowtpZ ratiompZ gapmageZ gapmrelZ".split()
    if ver >= 11:
        keys += "rlp rp rrel rage dlp dpred drel dage rlpZ rpZ rrelZ rageZ dlpZ dpredZ drelZ dageZ res_pZ res_rZ res_lpZ".split()
    X = np.empty((len(a), len(keys)), np.float32)
    Z = np.empty((len(b), len(keys)), np.float32)
    for j, k in enumerate(keys):
        x = a[k].to_numpy()
        z = b[k].to_numpy()
        mu = np.nanmean(x)
        sd = np.nanstd(x) + 1e-6

        def scale(u):
            return np.nan_to_num((u - mu) / sd, nan=-1.5).clip(-5, 5)

        X[:, j] = scale(x)
        Z[:, j] = scale(z)
    size, y, ideal, _ = info(a)
    return (
        torch.from_numpy(X),
        torch.from_numpy(Z),
        size,
        torch.tensor(y / ideal, dtype=torch.float32),
    )


class DeepSet(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.first = nn.Sequential(nn.Linear(n, 96), nn.BatchNorm1d(96), nn.SiLU())
        self.second = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(192, 48),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(48, 1),
        )

    def forward(self, x, lengths):
        h = self.first(x)
        lens = torch.from_numpy(lengths)
        m = torch.segment_reduce(h, "mean", lengths=lens)
        xc = h - m.repeat_interleave(lens, dim=0)
        return self.second(torch.cat([h, xc], dim=1))


def fit(X, Z, size, Y, seed, epochs, sets, chunks):
    torch.manual_seed(seed)
    net = (
        DeepSet(X.shape[1])
        if sets
        else nn.Sequential(
            nn.Linear(X.shape[1], 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 48),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(48, 1),
        )
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    ends = np.cumsum(size)
    preds = []
    for ep in range(1, epochs + 1):
        net.train()
        for batch in torch.randperm(len(size)).split(384):
            lengths = size[batch.numpy()]
            ids = np.repeat(np.arange(len(batch)), lengths)
            ix = torch.from_numpy(
                np.arange(len(ids)) + (ends[batch.numpy()] - np.cumsum(lengths))[ids]
            )
            u = (net(X[ix], lengths) if sets else net(X[ix])).flatten().clamp(-12, 12)
            denom = torch.zeros(len(batch)).index_add_(
                0, torch.from_numpy(ids), u.exp()
            )
            loss = ((denom.log()[ids] - u) * Y[ix]).sum() / len(batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep >= epochs - 5:
            net.eval()
            with torch.no_grad():
                parts = (
                    [net(Z[lo:hi], sizes) for lo, hi, sizes in chunks]
                    if sets
                    else [net(xx) for xx in Z.split(16384)]
                )
                preds.append(torch.cat(parts).flatten().numpy())
            z = np.mean(preds[-6:], axis=0)
    return z


ver = int(sys.argv[1])
a = features("train", ver)
b = features("test", ver)
if ver == 2:
    np.save("t2nn11_131", network(a, b, 131, 11))
else:
    testsz = np.unique(b["g"].to_numpy(), return_counts=True)[1]
    chunks = []
    lo = 0
    for i in range(0, len(testsz), 512):
        sizes = testsz[i : i + 512]
        hi = lo + sizes.sum()
        chunks.append((lo, hi, sizes))
        lo = hi
    args = process(a, b, ver)
    del a, b
    for spec in sys.argv[2:]:
        tag, seed, epochs, arch = spec.split(",")
        np.save(tag, fit(*args, int(seed), int(epochs), arch == "sets", chunks))

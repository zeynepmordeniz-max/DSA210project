"""Do I stay on the same YouTube channel more often than chance?

Usage: python hypothesistesting.py [path/to/watch-history.json]
Writes: data/test_results.csv, data/channel_summary.csv, data/selected_examples.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DEFAULT_RAW = ROOT / "raw" / "watch-history.json"
N_PERM = 10_000
SEED = 42


# ---------- 1. Load and clean ----------
def load_videos(path=DEFAULT_RAW):
    """Return one row per watched video, oldest first (ads and posts removed)."""
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    rows, dropped = [], {"ads": 0, "posts": 0}
    for r in records:
        # Ads carry a "details" field ("From Google Ads" / "Google Reklamlar'dan")
        if any("Google" in d.get("name", "") for d in r.get("details", [])):
            dropped["ads"] += 1
            continue
        if "/post/" in r.get("titleUrl", ""):
            dropped["posts"] += 1
            continue
        channel = (r.get("subtitles") or [{}])[0]
        rows.append({
            "time": r["time"],
            "video": r.get("titleUrl"),
            "channel": channel.get("name"),
            "channel_url": channel.get("url"),
        })
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], format="ISO8601", utc=True)
    df = df.sort_values("time").reset_index(drop=True)
    df["is_music"] = df["channel"].map(is_music_channel)
    df.attrs["dropped"] = dropped
    df.attrs["raw"] = len(records)
    return df


MUSIC = {
    line.strip()
    for line in (DATA / "music_channels.txt").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.startswith("#")
}


def is_music_channel(name):
    return bool(name) and (name.endswith("- Topic") or name.endswith("VEVO") or name in MUSIC)


# ---------- 2. Sessions, transitions, runs ----------
def add_sessions(df, gap_minutes=30):
    """A gap longer than gap_minutes between two records starts a new session."""
    df = df.copy()
    gap = df["time"].diff().dt.total_seconds() / 60
    df["session"] = (~(gap <= gap_minutes)).cumsum()
    return df


def codes(df):
    """Channel as integer; unknown channels get unique codes so they never match."""
    c = pd.factorize(df["channel_url"])[0].copy()
    c[c == -1] = -1 - np.arange((c == -1).sum())
    return c


def eligible_mask(df):
    """Neighbouring pairs in one session where both channels are known."""
    s, known = df["session"].to_numpy(), df["channel_url"].notna().to_numpy()
    return (s[1:] == s[:-1]) & known[1:] & known[:-1]


def runs(df):
    """Consecutive same-channel blocks inside a session."""
    c, s = codes(df), df["session"].to_numpy()
    new = np.r_[True, (c[1:] != c[:-1]) | (s[1:] != s[:-1])]
    return df.assign(run=new.cumsum()).groupby("run").agg(
        channel=("channel", "first"), start=("time", "first"),
        end=("time", "last"), length=("time", "size"))


# ---------- 3. Permutation test ----------
def permutation_test(df, within_type=False, pairs=None, n=N_PERM, seed=SEED):
    """Shuffle channel order inside each session and compare same-channel rates.

    within_type=True shuffles music only with music and other only with other,
    so the pattern cannot come merely from watching each type in blocks.
    pairs optionally restricts which neighbouring pairs are counted.
    """
    rng = np.random.default_rng(seed)
    c = codes(df)
    mask = eligible_mask(df) if pairs is None else eligible_mask(df) & pairs
    group = df["session"].to_numpy() * 2
    if within_type:
        group = group + df["is_music"].to_numpy().astype(int)
    slots = np.argsort(group, kind="stable")
    total = int(mask.sum())
    same = int((mask & (c[1:] == c[:-1])).sum())
    sims = np.empty(n)
    for i in range(n):
        shuffled = np.empty_like(c)
        shuffled[slots] = c[np.lexsort((rng.random(len(c)), group))]
        sims[i] = (mask & (shuffled[1:] == shuffled[:-1])).sum()
    return {
        "videos": len(df), "sessions": df["session"].nunique(),
        "eligible": total, "same_channel": same,
        "observed_rate": same / total, "expected_rate": sims.mean() / total,
        "expected_low": np.percentile(sims, 2.5) / total,
        "expected_high": np.percentile(sims, 97.5) / total,
        "p_value": (1 + (sims >= same).sum()) / (n + 1),
        "sims": sims / total,
    }


def all_tests(df):
    base = add_sessions(df, 30)
    out = {"Primary: 30 min sessions": permutation_test(base)}
    for m in (60, 90):
        out[f"{m} min sessions"] = permutation_test(add_sessions(df, m))
    norepeat = df[df["video"] != df["video"].shift()].reset_index(drop=True)
    out["Back-to-back repeats removed"] = permutation_test(add_sessions(norepeat))
    to_next = -df["time"].diff(-1).dt.total_seconds()
    noskip = df[~(to_next < 30)].reset_index(drop=True)
    out["Skips under 30 s removed"] = permutation_test(add_sessions(noskip))
    top = df["channel_url"].value_counts().index[0]
    notop = df[df["channel_url"] != top].reset_index(drop=True)
    out["Most-watched channel removed"] = permutation_test(add_sessions(notop))
    out["Shuffled within music / other"] = permutation_test(base, within_type=True)
    m = base["is_music"].to_numpy()
    out["Music to music only"] = permutation_test(base, True, m[1:] & m[:-1])
    out["Other to other only"] = permutation_test(base, True, ~m[1:] & ~m[:-1])
    return out


# ---------- 4. Tables ----------
def channel_summary(df):
    """Only channels with at least one same-channel transition."""
    df = add_sessions(df)
    c, mask = codes(df), eligible_mask(df)
    df["followed"] = np.r_[mask, False]
    df["same_next"] = np.r_[mask & (c[1:] == c[:-1]), False]
    t = df.groupby("channel_url").agg(
        channel=("channel", "first"), videos=("time", "size"),
        with_next_video=("followed", "sum"), same_channel_next=("same_next", "sum"))
    longest = runs(df).groupby("channel")["length"].max()
    t["longest_run"] = t["channel"].map(longest)
    t["continuation_rate"] = (t["same_channel_next"] / t["with_next_video"]).round(3)
    t = t[t["same_channel_next"] > 0].sort_values(
        ["same_channel_next", "videos"], ascending=False)
    return t.reset_index(drop=True)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RAW
    df = load_videos(path)
    print(f"{df.attrs['raw']} raw records, removed {df.attrs['dropped']}, {len(df)} videos,"
          f" {df['channel_url'].nunique()} channels, {df['is_music'].sum()} music videos")
    res = pd.DataFrame(all_tests(df)).T.drop(columns="sims")
    res.index.name = "test"
    cols = ["observed_rate", "expected_rate", "expected_low", "expected_high"]
    res[cols] = res[cols].astype(float).round(3)
    res["p_value"] = res["p_value"].astype(float).round(4)
    print(res.to_string())
    res.to_csv(DATA / "test_results.csv")
    channel_summary(df).to_csv(DATA / "channel_summary.csv", index=False)
    r = runs(add_sessions(df))
    print("\nRun lengths:\n", r["length"].value_counts().sort_index().to_string())
    ex = r[r["length"] >= 3].sort_values(["length", "start"], ascending=[False, True])
    for col in ("start", "end"):
        ex[col] = ex[col].dt.strftime("%Y-%m-%d %H:%M UTC")
    ex.to_csv(DATA / "selected_examples.csv", index=False)
    print("\n", ex.to_string(index=False))
    print("\n", channel_summary(df).to_string(index=False))


if __name__ == "__main__":
    main()

# One Video Leads to Another: A Statistical Analysis of My YouTube Viewing Habits
### DSA210 — Data Science Final Report// Zeynep Mordeniz 35531


## Table of Contents
1. Project Motivation
2. Research Question & Hypotheses
3. Data Sources & Collection
4. Data Preprocessing
5. Exploratory Data Analysis (EDA)
6. Statistical Hypothesis Testing
7. Results & Key Findings
8. Limitations
9. Conclusion & Future Work
10. How to Run
11. AI Usage
12. How Others Can Reproduce This Project

## 1. Project Motivation
YouTube makes it easy to move from one video to another through recommendations, playlists and autoplay. I became interested in whether my own viewing history shows a pattern of staying with the same channel across consecutive recorded videos.

In this project, I use my personal YouTube watch history to examine how often one video from a channel is followed by another recorded video from that same channel. My search history provides context for selected examples, but it cannot show why I chose to watch a particular video. The goal is to use my own activity data to describe my viewing patterns rather than rely only on memory.

## 2. Research Question & Hypotheses
Main Question: How often is a recorded YouTube video from one channel followed by another video from the same channel within a viewing session?

Supporting questions are how long consecutive same-channel sequences are, which channels appear in repeated sequences, whether results change with 30 vs 60 vs 90 minute thresholds, and what selected search-watch examples show.

H0: Given the channels observed in each session, the order of recorded videos does not produce an unusually high same-channel transition rate.
Ha: The observed same-channel transition rate is higher than expected when order is randomized within sessions.

Formal conclusions require full-data calculation. Examples alone do not establish the overall rate.

## 3. Data Sources & Collection
Dataset A is watch history from personal YouTube Takeout export, file `watch-history.json`. It contains video title, titleUrl, channel name and channel URL where available, and timestamp in UTC. Records supplied cover 25 September to 14 December 2026.

Dataset B is search history from personal YouTube Takeout export, file `search-history.json`. It contains search term and timestamp in UTC. It contains 21 records from 10 October to 12 December 2026 and is used only for context.

A search before a video does not prove causation. Raw files contain personal information and will not be published.

## 4. Data Preprocessing
Records are ordered by recorded UTC timestamps. Two entries identified as Google Ads and entries with `/post/` URLs that are community posts are excluded from video-sequence analysis. Channel identity is taken from channel URL when available. Records without channel information are treated as unknown and break a sequence. Repeated appearances of the same video at different times are kept as separate records.

For the primary analysis, consecutive eligible records belong to the same session when the gap is no more than 30 minutes. A longer gap starts a new session. This is an operational rule, not proof that viewing ended. Analysis also compares 60 and 90 minute thresholds.

```python
videos.sort(key=lambda r: r["time"])
# same session if gap <= 30 min, else new session
# same-channel transition = two known channels equal in same session
```

## 5. Exploratory Data Analysis (EDA)
EDA will cover number of sessions, session lengths, gap distribution, run-length distribution of 1, 2, 3, 4 or more, and channel-level summary of events, runs, longest run and continuation rate. Full summaries require complete file processing.

Selected examples from supplied records, not full-dataset ranking:

| Date | Channel | Records | Interval UTC |
|---|---|---:|---|
| 5 Dec 2026 | Berkcan Güven | 6 | 10:59:39-11:47:59 |
| 8 Nov 2026 | Savaş Kurtbaba | 4 | 19:50:07-19:53:12 |
| 8 Nov 2026 | Enes Yilmazer Türkiye | 3 | 20:47:27-21:33:24 |
| 13 Dec 2026 | Hale Cabbar | 2 | 08:20:03-08:30:50 |

A seventh Berkcan Güven record at about 12:31 UTC on 5 December is a different session. Three Hale Cabbar records on 14 December have gaps over 30 minutes, so they are not a run under primary rule.

## 6. Statistical Hypothesis Testing
Full code is in `hypothesistesting.py`.

Test 1 is same-channel transition rate: same-channel transitions divided by eligible transitions. Eligible means both adjacent records have known channels in same session.

```python
rate = same / eligible if eligible else None
```

Test 2 is within-session permutation test with 10,000 shuffles keeping session boundaries and counts. It reports observed rate, reference distribution and p-value. A small p-value shows unusual pattern, not cause.

Test 3 is sensitivity checks for 30 vs 60 vs 90 minutes, repeat handling, and content split.

## 7. Results & Key Findings
Inspected records contain six-record Berkcan Güven and four-record Savaş Kurtbaba sequences under 30-minute rule. Overall frequency, rate, p-value and ranking require full-data calculation and are not reported yet.

Search example `Benim adım Berkcan` shortly before Berkcan Güven viewing on 5 December 2026 is descriptive only.

## 8. Limitations
Logs show recorded events, not full watching. 30-min rule is assumption. Channel is not always creator. Reason such as autoplay vs choice is unknown. Single-person data cannot be generalized. History may be incomplete.

Self-reported context: I usually watch back-to-back when relaxed or in a good mood. Sometimes I fall asleep and later videos start through autoplay. This is my recollection, not measured in logs.

## 9. Conclusion & Future Work
Examples show same-channel sequences exist. Full calculation is needed for overall rate and reference comparison. Future work is systematic threshold comparison and content-type split.

## 10. How to Run
```bash
pip install pandas numpy matplotlib scipy
python hypothesistesting.py
```

Structure:
```
├── data/
│   ├── channel_summary.csv
│   └── selected_examples.csv
├── EDA/
├── hypothesistesting.py
└── README.md
```

## 11. AI Usage
AI assistance was used to help organize and draft the project documentation and to improve code readability. Data collection, analysis decisions, hypothesis formulation, and interpretation of results are my own work.

## 12. How Others Can Reproduce This Project
### Step 1: Request your YouTube data
1. Go to Google Takeout page.
2. Log in with the Google account you use for YouTube.
3. Click Deselect all.
4. Scroll to the bottom of the page.
5. Check YouTube and YouTube Music.
6. Click All YouTube data included under it.
7. Check only History. Other options are not needed for this project.

### Step 2: Select file format
Click Multiple formats. Change History format from HTML to JSON. JSON makes analysis with Python easier.

### Step 3: Export settings
Click Next step and set delivery method to Send download link via email, frequency to Export once, file type to .zip, file size to 2 GB. Then click Create export. Google will send the link by email. It can arrive in a few hours, but it can also take a few days.

### Step 4: Find the needed files
When you open the ZIP file, look for:
```
Takeout
  YouTube and YouTube Music
    history
      watch-history.json
      search-history.json
```
From these files we get video names, channel names, watch dates, times and searches. If YouTube history is off or auto-delete is on, old records may be missing.

### Step 5: Run the same analysis
1. Keep raw files local. Do not upload them to a public repo.
2. Apply filtering from Section 4.
3. Build sessions with 30-minute gap rule.
4. Calculate same-channel rate:
```python
rate = same / eligible if eligible else None
```
5. Run `python hypothesistesting.py` for permutation test.

Privacy note: Never upload raw Takeout files to a public repository. Share only aggregated tables.

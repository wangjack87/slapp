# Extra sign data: sources for everyday signs missing from Kaggle `asl-signs`

Research date: 2026-12-07. Goal: find isolated-sign ASL data for the conversational signs listed under
"Gaps" in `docs/CURRICULUM.md`, so they can become *checkable* (train the recognizer) and get skeleton demos,
with licensing that allows a free public web app on GitHub Pages.

**Nothing in this document is legal advice. Nothing has been accepted, agreed to or signed up for.**
Every "the user must decide" item is listed in the last section.

## TL;DR

1. **PopSign ASL v2.1 (Georgia Tech / NTID), CC BY 4.0: best option.** It is the same project, the same
   phone-selfie recording setup and the same Deaf-signer pool as the Kaggle `asl-signs` data (which is PopSign
   v1.0's 250 signs as MediaPipe landmarks). v2 extends the vocabulary to the full ~562-concept
   MacArthur-Bates CDI, and v2.1 is listed as CC BY 4.0 with open download (no click-through). Several missing
   signs are confirmed in its sign list (FRIEND, HELP, COFFEE, BUY, SISTER, TEACHER), others are likely. It
   has hundreds of examples per sign, so models stay comparable to the current ones. What's blocking us: the
   host `signdata.cc.gatech.edu` is **blocked by this container's proxy**, so I could not check the full sign
   list or the file layout, or download anything. Also, the dataset page's numbers are inconsistent (see below),
   so we have to check that v2.1 really ships videos for the *new* signs.
   It won't help with adult-only words (NAME, MEET, DEAF, HEARING, SIGN, LEARN, UNDERSTAND, KNOW, SORRY, ...),
   which a toddler vocabulary probably lacks.
2. **For those adult-only signs no source has clean, permissive terms.** The best coverage is
   **WLASL** (2,000 glosses, covers 46 of the 48 gap glosses, about 10-20 clips per sign), under the
   **C-UDA 1.0**, which you must agree to. C-UDA says trained models are unrestricted "Results". But WLASL's clips
   are scraped from third-party sites (YouTube, Signing Savvy, Handspeak, ASL Pro, Spread the Sign, ...)
   whose copyright WLASL's authors do not hold. A model trained on it is defensible under C-UDA. **Skeleton
   demos replayed from individual WLASL clips are not clearly allowed** (see the license section). Usable with
   care, and the user decides.
3. **ASL Citizen (Microsoft, 2,731 signs, 83k videos) and Sem-Lex (3,149 signs, 91k videos) are the
   best-quality data, but both are research or non-commercial only.** ASL Citizen's license forbids distributing
   the data "or your modifications to the data" and allows use only for "non-commercial, non-revenue
   generating, research purposes". A public learning app is very likely outside that. The way forward is to
   ask Microsoft (`ASL_Citizen@microsoft.com`) for permission.
4. **The pilot extraction works.** `ml/extra/extract_landmarks.py` writes the exact Kaggle parquet schema
   (543 landmarks, face/left_hand/pose/right_hand) using MediaPipe Tasks `HolisticLandmarker` on CPU. Measured
   speed: about 26-31 frames/s per process and about 43 frames/s across this 4-core box. I could not pilot on
   real sign videos, because every candidate host was either proxy-blocked or needs terms to be accepted first.
   Details and estimates are below.

## Network reachability from this container (tested 2026-12-07)

Proxy-blocked (HTTP 403 on CONNECT, "no rule or network setting allows this host"): `signdata.cc.gatech.edu`
(PopSign), `download.microsoft.com` (ASL Citizen zip), `huggingface.co`, `zenodo.org`, `osf.io`, `figshare.com`,
`dataverse.harvard.edu`, `www.youtube.com`, `drive.google.com`, `www.dropbox.com`, `www.bu.edu`, `signlab.bu.edu`,
`dai.cs.rutgers.edu` (ASLLVD), `how2sign.github.io`, `asl-lex.org`, `aslsignbank.haskins.yale.edu`,
`www.handspeak.com`, `media.spreadthesign.com`, `signstock.blob.core.windows.net`, `www.lifeprint.com`,
`www.nvidia.com`, `registry.opendata.aws`, `repository.gatech.edu`, `arxiv.org`, `upload.wikimedia.org`.

Reachable: `raw.githubusercontent.com` and anonymous `git clone` of public GitHub repos, `www.microsoft.com`
(web pages only, not the download host), `www.kaggle.com` (downloads need a Kaggle account and token),
`pypi.org`/`files.pythonhosted.org`, `storage.googleapis.com` (MediaPipe models), `s3-us-west-1.amazonaws.com`.

To pilot PopSign, the user (or the main agent, with the user's approval) has to allow
**`signdata.cc.gatech.edu`** in the session's network settings.

## Datasets compared

| Dataset | Vocab | Signers / examples | Format, size | Gap-sign coverage | License | Public-app verdict |
|---|---|---|---|---|---|---|
| **Kaggle `asl-signs`** (current) | 250 | 21 signers in the Kaggle release, ~94k sequences | MediaPipe Holistic parquet | 0 (by definition) | CC BY 4.0 | OK (already used) |
| **PopSign ASL v2.1** | 562 (CDI) | v2 paper: 76 Deaf signers, 314k usable clips (~559/sign); v2.1 page says 47 signers / 200,686 videos (looks copied from v1.0) | Phone selfie video, per-sign `.tar` per category/split; ~1.1 TB total; no landmarks known | 6 seen in v2.1 list + 4 in v2.0 preview + ~21 likely (see table) | **CC BY 4.0** | **Yes**, with attribution. Host blocked here |
| **WLASL** v0.3 | 2,000 | 750 clip entries for our gap signs, ~8-18 signers/sign; links rot (YouTube and dictionary sites) | JSON of URLs plus a downloader; missing videos "on request" via Google Form | **46 of 48** (not HOW-MUCH, DON'T-KNOW) | **C-UDA 1.0** (must agree) | Model: arguably yes. Demos from clips: unclear. Third-party video copyright: risk |
| **ASL Citizen** (Microsoft) | 2,731 (ASL-LEX) | 52 signers, ~84k videos | Webcam video, `ASL_Citizen.zip` 42.8 GB | Likely high; **not verified** (gloss list is inside the zip; download host blocked) | MSR research license | **No** without written permission |
| **Sem-Lex** (BU) | 3,149 | 41 Deaf signers, 91,148 videos | Video; Google-Form terms gate | Likely high; not verified | CC BY-NC-SA 4.0 (per catalog) + terms form | No (non-commercial, share-alike, terms gate). Free app is non-commercial, but NC-SA plus the form makes it the user's call |
| **MS-ASL** (Microsoft) | 1,000 | 200+ signers, ~25k clips | YouTube URLs (1.9 MB zip) | Probably most of the 48 (not verified) | Microsoft research terms (could not retrieve exact text) | Not recommended (YouTube-sourced, research terms) |
| **ASLLVD** (BU/Rutgers) | ~3,300 | 1-6 signers/sign, ~9,800 tokens | Multi-angle studio video | Likely high | ASLLRP Sign Bank terms: commercial use needs written permission, no redistribution | Too few signers per sign; restrictive |
| **How2Sign** | continuous | 11 signers, 80 h | Video + OpenPose | n/a (sentences, not isolated) | CC BY-NC 4.0, "research purposes only" | Not useful for isolated recognition |
| **ASL-LEX 2.0 / ASL Signbank** | ~2,700 / ~3,000 | 1 model per sign | Reference videos | High | ASL Signbank: CC BY-NC-SA 4.0; ASL-LEX: could not confirm | One signer per sign: useless for training. At most a demo reference, under NC-SA |
| **NVIDIA "Signs" / ASL 1000** | 1,000 (goal), 400k clips | Volunteer and pro signers | Video + frames + landmark JSON; gated S3 | Likely high (conversational learning vocabulary); not verified | NVIDIA Data License for ASL Project (accept + describe use case) | Possibly yes. The grant is "for use in advancing technology for the Deaf community". Needs the user to read and accept |

### Per-sign coverage (gap list from `docs/CURRICULUM.md`)

WLASL counts are from `WLASL_v0.3.json` (downloaded and parsed here). These are listed entries; expect
about 30-50% dead links for YouTube and dictionary-site URLs. PopSign v2.1: **Y** = sign name seen in the v2.1
sign list (through a search-engine index of the blocked site), **Y(2.0)** = seen in the unreleased v2.0 vocabulary
preview only, **likely** = an MB-CDI word, so probably in the 562-concept list but not seen, **unlikely** = not
a toddler CDI concept. ASL Citizen, Sem-Lex and NVIDIA are unverified (gloss lists not reachable). ASL-LEX-based
lexicons contain essentially all of these, so I'd guess they cover them well.

| Gap sign | WLASL gloss: clips / signers | PopSign v2.1 |
|---|---|---|
| NAME | name: 16 / 14 | unlikely |
| MEET | meet: 19 / 16 | unlikely |
| NICE (NICE-TO-MEET-YOU) | nice: 14 / 13 | likely |
| I / ME | i: 7 / 7; me: 9 / 9 | likely (CDI pronouns) |
| YOU | you: 16 / 13 | likely (Kaggle already has `yourself`) |
| FRIEND | friend: 16 / 15 | **Y** |
| NEIGHBOR | neighbor: 12 / 9 | likely |
| WELCOME | welcome: 10 / 9 | unlikely |
| DEAF | deaf: 23 / 18 | unlikely |
| HEARING | hearing: 20 / 15 | unlikely |
| SIGN / ASL | sign: 15 / 13; asl: 12 / 11 | unlikely |
| LEARN | learn: 17 / 16 | unlikely |
| TEACHER | teacher: 17 / 14 | **Y** |
| WHAT | what: 21 / 18 | Y(2.0) |
| HOW | how: 18 / 14 | likely |
| WHEN | when: 14 / 14 | Y(2.0) |
| WHICH | which: 14 / 13 | Y(2.0) |
| HOW-MUCH | (none) | unlikely |
| SORRY | sorry: 14 / 12 | unlikely |
| EXCUSE-ME | excuse: 9 / 8 | unlikely |
| AGAIN / REPEAT | again: 16 / 15; repeat: 9 / 8 | unlikely |
| SLOW | slow: 13 / 13 | likely |
| UNDERSTAND | understand: 14 / 14 | unlikely |
| KNOW | know: 16 / 14 | unlikely |
| DON'T-KNOW | (none) | unlikely |
| HELP | help: 22 / 15 | **Y** |
| WANT | want: 19 / 16 | likely |
| NEED | need: 18 / 14 | likely |
| LOVE | love: 12 / 10 | likely |
| GOOD | good: 16 / 15 | likely |
| OK | ok: 14 / 11 | unlikely |
| LIVE | live: 15 / 12 | unlikely |
| WORK | work: 19 / 17 | Y(2.0) |
| BUY | buy: 16 / 14 | **Y** |
| PAY | pay: 14 / 11 | unlikely |
| FAMILY | family: 20 / 16 | unlikely |
| SISTER | sister: 14 / 12 | **Y** |
| SCHOOL | school: 19 / 18 | likely |
| MONEY | money: 14 / 13 | likely |
| COFFEE | coffee: 16 / 14 | **Y** |
| TEA | tea: 17 / 14 | likely |
| BATHROOM | bathroom: 16 / 15 | likely |
| PHONE | phone: 13 / 12 | likely (Kaggle has `callonphone`) |
| WEATHER | weather: 13 / 10 | unlikely |
| COLD | cold: 16 / 15 | likely |
| TODAY | today: 14 / 11 | likely |
| DAY | day: 15 / 15 | likely |
| WEEK | week: 17 / 14 | unlikely |

WLASL totals for these signs: 750 clip entries. By host: YouTube/youtu.be 262, signingsavvy 76,
signstock 66, handspeak 63, asldeafined 58, aslpro 49, aslsearch 46, spreadthesign 39, s3 39,
aslsignbank 36, aslbricks 13.

## Licenses, with exact quotes

### PopSign ASL v1.0 / v2.1: CC BY 4.0
- Dataset pages: https://signdata.cc.gatech.edu/view/datasets/popsign_v2_1/index.html (v2.1),
  https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/ (v1.0). Download guide:
  https://signdata.cc.gatech.edu/view/guides/downloading_popsign/index.html
- Quoted from the dataset pages (through the search index): "Popsign v2.1 is licensed under CC BY 4.0." The v2.0
  page says: "This version is not released. The website has preview of the dataset to showcase the new
  vocabulary of the dataset, however the underlying videos for this dataset are currently unavailable."
- v2.0 paper: Neubauer, Gupta, Shahryar, So, Martin, Starner, "PopSign v2.0: Extending an Isolated American Sign
  Language Dataset to Over 360,000 Examples of 562 Concepts", IEEE FG 2026
  (https://ieeexplore.ieee.org/abstract/document/11556933). It reports "over 372,000 examples ... made by 76
  consenting Deaf adult signers", 314,190 kept after review, and CC BY 4.0 data / MIT code.
- CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) allows sharing and adapting "for any purpose,
  even commercially", as long as you "give appropriate credit, provide a link to the license, and indicate if
  changes were made". Training a model, publishing it, and showing derived skeleton animations are all fine with
  attribution. There is no click-through agreement.
- **Inconsistency to check:** the v2.1 page lists 562 signs, but also "47 signers" and "200,686 total videos",
  which are the v1.0 numbers. It also says "Current Version: 1.0, Sept 2023". So v2.1 may not (yet) contain
  videos for the 312 new concepts. `ml/extra/fetch_popsign.py --dry-run` answers this once the host is
  reachable.
- Download layout (from the guide): `https://signdata.cc.gatech.edu/data/$dataset/$category/$set_split/$sign.tar`,
  categories `game` / `non-game`, splits `train` / `val` / `test`. It is wget/curl friendly and needs no account.

### WLASL: Computational Use of Data Agreement (C-UDA 1.0)
- Repo: https://github.com/dxli94/WLASL. README: "`C-UDA-1.0.pdf`: the Computational Use of Data Agreement
  (C-UDA) agreement. **You must read and agree with the terms before using the dataset.**" and "Licensed under the
  Computational Use of Data Agreement (C-UDA)." Missing videos: "Submit a video request by agreeing to terms of
  use at [Google Form]".
- C-UDA 1.0 text (https://github.com/microsoft/Computational-Use-of-Data-Agreement):
  - 1.1 "You may use, modify, and distribute the Data made available to you by the Data Provider under this
    C-UDA for Computational Use if you follow the C-UDA's terms."
  - 2.1 "You agree that you will use the Data solely for Computational Use."
  - 2.2 "The C-UDA does not impose any restriction with respect to the use, modification, or distribution of
    Results."
  - 5.1 "'Computational Use' means activities necessary to enable the use of Data (alone or along with other
    material) for analysis by a computer."
  - 5.5 "'Result' means anything that you develop or improve from your use of Data that does not include more
    than a de minimis portion of the Data on which the use is based. Results may include de minimis portions of
    the Data necessary to report on or explain use that has been conducted with the Data." and "Artificial
    intelligence models trained on Data (and which do not include more than a de minimis portion of Data) are
    Results."
- What this means for us:
  - A trained recognizer is a "Result", so it is unrestricted and can be published.
  - A per-clip skeleton demo replays one signer's full motion. That is arguably more than a de minimis portion of
    that clip, so it is probably *not* a Result. Showing it to app users is not obviously "Computational Use".
    **Don't use WLASL clips for demos.** Keep PopSign/Kaggle demos, or record our own.
  - The data provider can only license what it owns. C-UDA 1.3 says it does not restrict material usable "under
    any other legal exception or limitation", but WLASL's videos belong to YouTube uploaders and commercial
    dictionary sites. Some of those (for example Handspeak, Signing Savvy) have terms that forbid copying or
    scraping. Downloading them is the user's risk call.

### ASL Citizen: Microsoft Research license (research only)
- License page: https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/ ; project page:
  https://www.microsoft.com/en-us/research/project/asl-citizen/ ; download:
  https://www.microsoft.com/en-us/download/details.aspx?id=105253 (`ASL_Citizen.zip` 42.8 GB, host blocked here).
- Quotes:
  - "Subject to the terms of this agreement, you have the below rights, if applicable, to use the Materials
    solely for non-commercial, non-revenue generating, research purposes"
  - Data: "you may use and modify the data, but your use and modification must be consistent with the consent
    under which the data was provided and/or gathered and you may not distribute the data or your modifications
    to the data."
  - "share, publish, distribute or lend the Materials" (prohibited) and "provide the Materials as a stand-alone
    hosted solution for others to use" (prohibited).
  - Publication only if "no material or substantial portion of the Materials is included in any such
    publication or presentation."
  - Project page: "If you are interested in commercial use, please contact ASL_Citizen@microsoft.com."
- Verdict: a public learning app is not "research". Extracted landmarks and demo animations are "modifications
  to the data" and cannot be distributed. Shipping a model trained on it in a public product needs Microsoft's
  permission. (The companion code repo https://github.com/microsoft/ASL-citizen-code is MIT and includes a
  MediaPipe Holistic extraction script. Its README estimates "approximately 7 days" to extract the whole set.)

### Sem-Lex Benchmark
- https://github.com/leekezar/SemLex (the repo's LICENSE file is Apache-2.0, for the code). README: "The videos are
  available for public download. Please read and agree to the terms of use [Google Form] to access the download
  links." The LREC catalog (https://www.sign-lang.uni-hamburg.de/lrec/data/semlexbenchmark.html) and the paper
  give **CC BY-NC-SA 4.0**. I could not read the form's terms (docs.google.com is not available to me), and I did
  not submit it.

### Others
- MS-ASL: https://www.microsoft.com/en-us/research/project/ms-asl/ (a 1.9 MB zip of YouTube links). I could not
  retrieve its license text. It is YouTube-sourced and research-oriented, so I don't recommend it.
- ASLLVD: terms at https://www.bu.edu/asllrp/signbank-terms.pdf: "By downloading these video files, you are
  agreeing to respect these conditions". It requires prior written permission for commercial use of the data
  "or of any work derived from them", and forbids redistribution.
- How2Sign: "Creative Commons Attribution-NonCommercial 4.0 International License", "publicly available for
  research purposes only" (https://how2sign.github.io). It is continuous signing, so it doesn't fit our needs.
- ASL Signbank (Haskins): CC BY-NC-SA 4.0 (https://aslsignbank.haskins.yale.edu/about/conditions/). Single
  signer per sign.
- NVIDIA ASL Project / "Signs" (https://www.nvidia.com/en-us/gated-resources/trustworthy-ai-american-sign-language/dataset,
  AWS "ASL 1000" https://registry.opendata.aws/asl_1000/, license PDF "NVIDIA Data License for ASL Project
  (4Feb2025)"): gated. You must accept the license and describe your use case. From a search summary (I could not
  open the PDF because www.nvidia.com is blocked): a non-exclusive, revocable, non-transferable grant for use "in
  advancing technology for the Deaf community"; prohibits other purposes, re-identifying people, profiling, and
  use that would make the data "subject to open-source licensing". Worth a look by the user: it targets exactly
  conversational learning vocabulary and ships landmarks. But read it in full first, especially the parts about
  redistributing derived landmarks (demos) and publishing models in an open-source repo.

## Recommendation (ranked)

1. **PopSign ASL v2.1 (CC BY 4.0).** Allow `signdata.cc.gatech.edu`, run
   `python -I ml/extra/fetch_popsign.py --dry-run --model x --signs friend help coffee buy sister teacher what
   when which work want need love good school money tea bathroom phone cold today day nice slow neighbor how i me you`
   to confirm which tars exist and how big they are, then fetch and extract. Same recording setup and signer
   population as the current training data, permissive license, and allows demos. Add the attribution
   ("PopSign ASL v2.1, Georgia Tech / RIT-NTID, CC BY 4.0") next to the existing Kaggle credit.
2. **NVIDIA ASL 1000**, if the user is willing to read and accept the NVIDIA ASL data license. It probably covers
   the adult conversation words PopSign lacks (NAME, MEET, DEAF, HEARING, SORRY, UNDERSTAND, ...) and ships
   landmarks. Only the user can accept those terms.
3. **WLASL (C-UDA)**, only for training the leftover adult-only signs, never for demos. Expect ~10 surviving
   clips per sign: too few for a strong classifier on its own, but enough for a few extra classes when
   combined with heavy augmentation. Domain shift (studio/dictionary video vs phone selfie) will hurt accuracy.
   Requires the user to agree to C-UDA and accept the third-party copyright risk.
4. **Ask Microsoft for ASL Citizen permission** (`ASL_Citizen@microsoft.com`). It is the best webcam-domain data
   (52 signers, ~30 videos/sign, home webcams just like our users), but currently research-only.
5. Not recommended: Sem-Lex (NC-SA + form), MS-ASL, ASLLVD, How2Sign, ASL-LEX/Signbank.

Whatever data we add, **demos for new signs should come only from CC BY sources (PopSign), or from our own
recordings with consent.**

## Pilot

### What was run
- `ml/extra/extract_landmarks.py`: video to Kaggle-schema parquet (`frame:int16, row_id, type,
  landmark_index:int16, x,y,z:double`, 543 rows per frame in face/left_hand/pose/right_hand order, NaN when
  missing). I checked that it reshapes to `(frames, 543, 3)` exactly like `ml/prepare_data.py: convert()`.
  - The current `mediapipe` wheel (1.3.0, Python 3.13) no longer ships the legacy `mp.solutions.holistic` used to
    build the Kaggle set. The script uses the Tasks API `HolisticLandmarker`
    (`holistic_landmarker.task`, float16, from storage.googleapis.com/mediapipe-models). Like the Kaggle data, it
    does not mirror frames. **Check handedness and face-landmark parity against Kaggle samples before mixing
    sources.** For example, compare the share of frames with the dominant hand in `right_hand`, and wrist and
    nose ranges, on a few shared signs (PopSign v2.1 also contains the 250 v1.0 signs, so extract a few of those
    and compare against the Kaggle parquet).
  - The system needed `libegl1` (`apt-get install -y libegl1`). The mediapipe wheel links libEGL even on CPU.
- `ml/extra/fetch_popsign.py`: per-sign tar download, extracts with `tarfile` `filter='data'`, runs landmark
  extraction, deletes each video right after extraction, writes `data/raw/extra/popsign_v2_1/index.csv`.
  **Not run:** the host is blocked (verified: `Tunnel connection failed: 403 Forbidden (agent proxy: no rule or
  network setting allows this host)`).

### Why no real sign videos were used
PopSign (CC BY 4.0, the only permissive source) is proxy-blocked. Every other source that is reachable or
partly reachable needs terms to be accepted first (WLASL C-UDA, ASL Citizen, Sem-Lex form, NVIDIA) or is
blocked too. As instructed, I did not accept any terms. **Speed was measured on synthetic 90-frame (3 s, 30 fps)
clips built from MediaPipe's own Apache-licensed test photos of people** (a full-body person with both hands
visible, etc.), with jitter. That gives a realistic per-frame workload (face, pose and both hands detected),
but it does not measure accuracy on real signing. All pilot videos and outputs were deleted afterwards.

### Measured speed (4 vCPU, 15 GB RAM, no GPU)
| Input | Throughput |
|---|---|
| 480x640, 1 process | 30-32 frames/s (about 2.9 s per 3-s clip) |
| 1080x1440, 1 process | ~26 frames/s (about 3.5 s per clip) |
| 1944x2592 (PopSign v2 capture resolution), 1 process | ~21 frames/s (about 4.2 s per clip) |
| 1080x1440, 4 processes in parallel | ~43 frames/s total (11.8 each) |

Output size: Kaggle-schema parquet ~16 KB/frame (1.46 MB per 90-frame clip with all parts detected). Reduced to
`ml/landmarks.py`'s 124-landmark float16 subset: 744 B/frame.

### Estimates
- **PopSign v2.1, ~30 gap signs** (if the new concepts are present): ~560 usable clips/sign gives ~17k clips.
  Assuming ~90 frames/clip (raw clips include lead-in/out; not measured), that is ~1.5M frames:
  - CPU time at 35-43 frames/s on this box: **about 10-12 hours** (full-res decode at the slower end; at least
    2x faster on an 8-16 core machine).
  - Download: ~1.1 TB / 562 signs ≈ **~2 GB per sign, ~60 GB transferred** in total. With per-tar
    delete-after-extract, peak disk is ~2-5 GB.
  - Landmark output: ~25 GB as Kaggle-schema parquet, or **~1.1 GB** if reduced to the 124-landmark float16 subset
    (recommended; `prepare_data.convert()` can run on each parquet as it is written).
- **WLASL, 46 gap signs**: 750 URLs, maybe ~400-500 still alive. ~2-3 s clips gives ~40k frames, so **under 20
  minutes** CPU and <1 GB of downloads. Most of the effort goes into link rot and trimming clips to the
  `frame_start`/`frame_end` in the JSON.

## What the user must decide or do

1. **Allow `signdata.cc.gatech.edu`** in this session's network settings, so PopSign v2.1 can be checked and
   fetched. No terms need accepting. CC BY 4.0 only needs attribution in the app's credits.
2. Optionally, **read and decide whether to accept the NVIDIA "Data License for ASL Project"** (gated, and it asks
   for a use-case description). If accepted, allow the NVIDIA / AWS hosts it uses.
3. Optionally, **decide whether to agree to WLASL's C-UDA** and accept the risk that its clips are third-party
   copyrighted videos (YouTube, Signing Savvy, Handspeak, ...). If yes, allow at least the video hosts (YouTube
   and the dictionary sites are blocked now). Use WLASL for training only, not demos.
4. Optionally, **email ASL_Citizen@microsoft.com** to request permission to use ASL Citizen in a free public
   learning app (a model trained on it, plus derived skeleton demos). Without that, don't use it.
5. Don't use Sem-Lex, ASLLVD, How2Sign or MS-ASL for this app unless the user reviews their terms and explicitly
   accepts the non-commercial / no-redistribution conditions.
6. For signs no permissive source covers (likely NAME, MEET, DEAF, HEARING, SIGN, LEARN, SORRY, UNDERSTAND,
   KNOW, ...): keep the "teach-only, not checked" mode, or record consenting Deaf signers ourselves.

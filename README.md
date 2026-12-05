<div align="center">

# Thresholding & Segmentation Studio

**Computer Vision — Task 4**

A desktop app that thresholds and segments medical and natural images,
with every algorithm written **from scratch** in Python + NumPy.

![Python](https://img.shields.io/badge/Python-3.8%2B-264653?logo=python&logoColor=white)
![PyQt5](https://img.shields.io/badge/GUI-PyQt5-2A9D8F)
![NumPy](https://img.shields.io/badge/Math-NumPy-2A9D8F?logo=numpy&logoColor=white)
![From scratch](https://img.shields.io/badge/Algorithms-from%20scratch-E76F51)

[Quick start](#-quick-start) •
[Using the app](#-using-the-app) •
[Methods](#-methods) •
[Architecture](#-architecture) •
[Self-tests](#-self-tests) •
[Design choices](#-design-choices) •
[Contributors](#-contributors)

</div>

---

## ✨ Overview

| | Part (a) — Thresholding | Part (b) — Unsupervised segmentation |
|---|---|---|
| **Goal** | Split a gray image into classes by intensity | Group pixels into regions without labels |
| **Images** | grayscale: MRI, CT | gray and color: face, Sphinx, MRI, CT |
| **Methods** | Optimal (iterative) · Otsu · Spectral (3 or 4 classes) · Local | K-means · Region growing · Agglomerative · Mean shift |
| **Output** | black/white image (or 3–4 gray levels) | every region painted with its mean color |

> **From scratch** means every method's steps and formulas are our own code. NumPy is used only for
> array arithmetic (sums, cumulative sums, matrix products, `argmax`). OpenCV is used **only** to read
> and write image files. No `cv2.threshold`, `cv2.kmeans`, scikit-learn or scikit-image.

---

## 🚀 Quick start

```bash
pip install -r requirements.txt     # numpy, PyQt5, matplotlib, opencv-python
python main.py
```

Requires Python 3.8+. Test images go in [`images/`](images/README.md) (MRI, CT, face, Sphinx), but
**Load Image** can open an image from anywhere on your computer.

---

## 🖥️ Using the app

```
┌─ Thresholding │ Segmentation ─────────────────────────────────────────────────────┐
│ ┌───────────────┐ ┌──────────────────────────┐ ┌──────────────────────────┐       │
│ │ [Load Image]  │ │                          │ │                          │       │
│ │ Method  [▼]   │ │        Original          │ │         Result           │       │
│ │ Parameters    │ │   (click = add seed)     │ │                          │       │
│ │  ...          │ │                          │ │                          │       │
│ │               │ └──────────────────────────┘ └──────────────────────────┘       │
│ │               │ ┌──────────────────────────────────────────────────────┐        │
│ │               │ │ Histogram + threshold lines   (Thresholding tab only)│        │
│ │ [Run]         │ └──────────────────────────────────────────────────────┘        │
│ └───────────────┘                                                                 │
├───────────────────────────────────────────────────────────────────────────────────┤
│ Otsu  |  T = 112  |  0.004 s                                       ← status bar   │
└───────────────────────────────────────────────────────────────────────────────────┘
```

```mermaid
flowchart LR
    A([Load Image]) --> B["Gray image + histogram<br/>computed once, cached"]
    B --> C{Pick method<br/>and parameters}
    C --> D([Run])
    D --> E[Result image]
    D --> F["Status bar:<br/>method, result, time"]
    C -. changing parameters<br/>recomputes nothing .-> C
```

### Thresholding tab

| Method | Parameters | Shown on the histogram |
|---|---|---|
| **Optimal** | none (first guess: the 4 corners are background) | 1 line at T |
| **Otsu** | none | 1 line at T |
| **Spectral** | classes: 3 or 4 | 2 or 3 lines |
| **Local** | block size 16–256 · inner method (Otsu / Optimal / Spectral) · min std 0–50 | none (each block has its own T) |

### Segmentation tab

| Method | Parameters |
|---|---|
| **K-means** | k 2–10 · use position (x, y) · xy weight |
| **Region growing** | threshold 1–100 · **click the image to add seeds** · *Clear seeds* |
| **Agglomerative** | clusters 2–10 · linkage (centroid / single / complete / average) · bins per channel 4–16 |
| **Mean shift** | color bandwidth 5–80 · use position · spatial bandwidth 10–200 · sample size 500–4000 |

Color images stay RGB, images without color are processed as 1-channel gray. Pixels that region
growing never reached are shown as a pale copy of the original, so they never look like a dark region. The status bar shows the number of regions and the time of the
method call alone (not the drawing).

---

## 🧠 Methods

<details open>
<summary><b>Shared conventions</b></summary>

| Rule | Value |
|---|---|
| Threshold rule (one function, `image_io.binarize`) | pixel `<= T` → 0 (black), `> T` → 255 (white) |
| Spectral output | class *k* of *n* → `round(k·255/(n−1))` → 0 / 128 / 255 (3 classes), 0 / 85 / 170 / 255 (4 classes) |
| Segmentation output | `(H, W)` label map, one integer per pixel. Region growing: 0 = not reached (shown pale) |
| Pixels as points (k-means, mean shift) | `[I]` gray, `[R, G, B]` color, plus `[x, y]` scaled to 0–255 when position is used |

</details>

### Part (a) — Thresholding

<details>
<summary><b>Optimal (iterative)</b> — T = midpoint of the two class means</summary>

```mermaid
flowchart LR
    A["First guess T<br/>(4 corners = background)"] --> B["Split pixels:<br/>at most T / above T"]
    B --> C["T_new = (μ_low + μ_high) / 2"]
    C --> D{"T changed by<br/>less than 0.5 ?"}
    D -- no --> B
    D -- yes --> E([T])
```

- **Why corners?** In medical images the corners are almost always background (air).
- **No repeated work:** the means only depend on *how many* pixels have each gray level, so the loop runs on
  the 256-bin histogram with cumulative sums built once. Each iteration is 2 lookups, not a pass over all pixels.
- **Limit:** works best when both classes have similar size and spread.

</details>

<details>
<summary><b>Otsu</b> — the threshold with the largest between-class variance</summary>

For every candidate *t* (class 1 = levels `0..t`, class 2 = `t+1..255`):

$$\sigma_B^2(t) = q_1(t)\,q_2(t)\,\big(\mu_1(t) - \mu_2(t)\big)^2$$

- Maximizing $\sigma_B^2$ = minimizing the variance **inside** each class, because their sum (the total
  variance) doesn't depend on *t*.
- **No repeated work:** going from *t* to *t+1* moves one gray level into class 1, so $q_1$ and $\mu_1$ are
  updated with running sums (the lecture's recursion) instead of re-summing the histogram.
- **Check:** the lecture's 3×3 example gives **T = 1**, which the self-test verifies.
- **Limits:** assumes two humps, struggles when one class is much smaller or the lighting is uneven.

</details>

<details>
<summary><b>Spectral (multi-Otsu)</b> — 2 or 3 thresholds for 3 or 4 classes</summary>

When the histogram has more than two humps (MRI: background / soft tissue / bright tissue):

$$\sigma_B^2 = \sum_k w_k\,(\mu_k - \mu_T)^2 \qquad \text{over } t_1 < t_2 \;(\text{or } t_1 < t_2 < t_3)$$

```
count
  │   ▄              ▄▄
  │  ███     ▄▄     ████
  │  ███    ████   ██████
  └──────┬────────┬────────
        t1       t2
     class 0 │ class 1 │ class 2   →   0 │ 128 │ 255
```

- With 2 classes this is exactly Otsu.
- **Score table:** each class's part of the sum depends only on where it starts and ends, so the score of
  every possible class `[a..b]` is computed **once**. Every threshold combination is then a sum of table entries.
- **Why not peak/valley?** Same principle as Otsu, nothing to tune, no histogram smoothing.

</details>

<details>
<summary><b>Local</b> — a global method run on each block</summary>

```
Global T (one for the image):        Local T (one per block):
┌─────────────────┐                  ┌────────┬────────┐
│ dark   │  lit   │   one T fails    │ T = 60 │ T = 110│
│ side   │  side  │                  ├────────┼────────┤
└─────────────────┘                  │ T = 55 │ T = 105│
                                     └────────┴────────┘
```

```mermaid
flowchart LR
    A[Global threshold of the<br/>same method, once] --> B{"For each block:<br/>std below min std ?"}
    B -- "yes (flat block)" --> C[Use the global threshold]
    B -- no --> D[Block histogram →<br/>Otsu / Optimal / Spectral]
    C --> E[Write block to output]
    D --> E
```

- A flat block contains one class only. Forcing two classes on it creates noise, so it takes the global threshold.
- Smaller blocks adapt better to lighting, larger blocks are more stable.

</details>

### Part (b) — Segmentation

<details>
<summary><b>K-means</b> — group pixels by value</summary>

```mermaid
flowchart LR
    A["k-means++:<br/>spread-out centers"] --> B["Assign: each pixel →<br/>nearest center"]
    B --> C["Update: each center →<br/>mean of its pixels"]
    C --> D{"centers moved<br/>less than tol ?"}
    D -- no --> B
    D -- yes --> E([labels])
```

- **k-means++:** each new center is picked with probability proportional to its squared distance from the
  nearest chosen center, so the start is spread out and bad local minima are rare.
- **Why it converges:** both steps lower the total squared distance, but it can stop at a local minimum.
- **Empty cluster:** moved to the pixel worst served by its own center.
- **Parameters:** small *k* → under-segmentation, large *k* → over-segmentation. Position (x, y) makes regions compact.

</details>

<details>
<summary><b>Region growing</b> — grow from seeds into similar neighbors</summary>

```
 . . . . . .        . . . . . .        . ■ ■ ■ . .
 . . ● . . .   →    . ■ ■ ■ . .   →    . ■ ■ ■ ■ .
 . . . . . .        . ■ ■ ■ . .        . ■ ■ ■ ■ .   stops at the object's edge
```

- Breadth-first from each clicked seed, 8 neighbors.
- A neighbor joins if its distance to the region's **current mean** ≤ threshold
  (`|a − b|` gray, Euclidean in RGB). The mean is updated only when a pixel joins.
- One region per seed. A taken pixel never moves to another region.
- **vs k-means:** two pixels with the same value can end up in different regions, because only touching pixels join.
- **Threshold:** low → stops early, holes. High → leaks through weak edges.

</details>

<details>
<summary><b>Agglomerative</b> — merge the two closest clusters, repeat</summary>

```
Step 0:  a  b  c  d  e                         ┌──────┴──────┐
Step 1:  (a b)  c  d  e                     ┌──┴──┐        ┌─┴─┐
Step 2:  (a b)  c  (d e)                  ┌─┴─┐   │        │   │
Step 3:  (a b c)  (d e)   ← n = 2         a   b   c        d   e
```

| Linkage | Distance between groups | Behaviour |
|---|---|---|
| single | closest pair | chaining, long thin clusters |
| complete | farthest pair | compact clusters |
| average | average of all pairs (squared distances) | in between |
| centroid | between the means | simple, default |

- Starting from single pixels needs an N×N matrix (65k × 65k ≈ 34 GB for 256×256). So it starts from one cluster
  per gray level, or per color bin (`bins_per_channel³`), weighted by pixel count.
- After each merge, distances are updated with the **Lance–Williams** formulas from the old distances, never from the pixels again.
- No randomness: same input → same result.

</details>

<details>
<summary><b>Mean shift</b> — climb to the density peaks; no k needed</summary>

```
density
   │      ╱╲               ╱╲
   │     ╱  ╲     ╱╲      ╱  ╲      ← 3 peaks = 3 regions
   │    ╱    ╲___╱  ╲____╱    ╲
   └──────────────────────────────── feature
        ●→→→●       ●→●     ←←●
```

- Features are divided by the bandwidths, so each window is a ball of radius 1. Each window moves to the mean
  of the points inside it until it stops; a window that has stopped is not moved again.
- Windows that end within 0.5 of each other share one mode = one region.
- **Speed:** runs on a random pixel sample (same density peaks), then every pixel takes its nearest mode.
- **Bandwidth:** smaller → more regions, larger → fewer.

</details>

### How the segmentation methods relate

| | K-means | Region growing | Agglomerative | Mean shift |
|---|---|---|---|---|
| Groups by | value | value + touching | value | value (+ position) |
| You choose | k | seeds + threshold | number of clusters | bandwidth |
| Random? | start (fixed seed) | no | no | sample (fixed seed) |
| Fixes | — | same value, different place | k-means' random start | k-means' "you must give k" |

---

## 🏗️ Architecture

```mermaid
flowchart TB
    main["main.py"] --> ui["ui.py<br/>window, tabs, histogram, clicks"]
    subgraph TH["thresholding/"]
        opt["optimal.py"]
        otsu["otsu.py"]
        spec["spectral.py"]
        loc["local.py"]
    end
    subgraph SG["segmentation/"]
        km["kmeans.py"]
        rg["region_growing.py"]
        ag["agglomerative.py"]
        ms["mean_shift.py"]
    end
    io["image_io.py<br/>shared helpers"]
    ui --> TH
    ui --> SG
    ui --> io
    loc --> otsu & opt & spec
    TH --> io
    SG --> io
```

**One method = one file.** Method functions never touch the UI: they take NumPy arrays and return NumPy
arrays, so each one can also run and be tested on its own.

### What happens when you press Run

```mermaid
sequenceDiagram
    participant U as User
    participant UI as ui.py
    participant M as method file
    participant IO as image_io.py
    U->>UI: Run
    UI->>UI: wait cursor, start timer
    UI->>M: e.g. otsu_threshold(gray) / kmeans_segment(img, k)
    M->>IO: compute_histogram / pixel_features / squared_distances
    IO-->>M: arrays
    M-->>UI: result (image or label map)
    UI->>UI: stop timer
    UI->>IO: labels_to_mean_color (segmentation)
    UI-->>U: result image + status bar (method, result, time)
```

If a method raises an error, the app shows it in a message box instead of crashing.

### Project structure

```
├── main.py                  starts the app
├── ui.py                    PyQt5 window: both tabs, clickable image, histogram, status bar
├── image_io.py              load · gray · histogram · binarize · pixel features ·
│                            squared distances · label → mean color · numpy → QPixmap
├── thresholding/
│   ├── optimal.py           Optimal (iterative)
│   ├── otsu.py              Otsu
│   ├── spectral.py          Spectral (multi-Otsu)
│   └── local.py             Local (block-wise)
├── segmentation/
│   ├── kmeans.py            K-means (k-means++)
│   ├── region_growing.py    Region growing
│   ├── agglomerative.py     Agglomerative (Lance–Williams)
│   └── mean_shift.py        Mean shift
├── images/                  test images
└── outputs/                 self-test results (not committed)
```

---

## 🧪 Self-tests

Every method file runs on its own, without the UI. From the repo root:

| Command | Image | Saves to `outputs/` |
|---|---|---|
| `python -m thresholding.otsu` | MRI (+ lecture 3×3 example, T must be 1) | `otsu.png` |
| `python -m thresholding.optimal` | MRI | `optimal_corners.png`, `optimal_mean.png` |
| `python -m thresholding.spectral` | MRI | `spectral_3.png`, `spectral_4.png` |
| `python -m thresholding.local` | MRI | `local_otsu.png`, `local_optimal.png`, `local_spectral.png` |
| `python -m segmentation.kmeans` | face | `kmeans.png` |
| `python -m segmentation.region_growing` | face (seed = center) | `region_growing.png` |
| `python -m segmentation.mean_shift` | face | `mean_shift.png` |
| `python -m segmentation.agglomerative` | face | `agglomerative_<linkage>.png` |

Each prints its time and result info.

---

## 🎯 Design choices

| Choice | Why |
|---|---|
| **Compute once, reuse** | Gray image and histogram are computed once per load; changing a parameter recomputes nothing until Run. |
| **Thresholds from the histogram** | 256 bins instead of every pixel; running sums and a score table instead of re-summing. |
| **Fast distances** | `‖a − b‖² = ‖a‖² − 2·a·b + ‖b‖²` builds only an n×m table, no n×m×d temporary: faster, far less memory. |
| **Spectral = multi-Otsu** | Same principle as Otsu, nothing to tune, no histogram smoothing. |
| **Seeds from clicks** | Clear in a demo; good seeds depend on the image. |
| **Agglomerative starts from bins** | Single pixels would need a 34 GB distance matrix. |
| **Mean shift on a sample** | A sample has the same density peaks; every pixel then takes its nearest mode. |
| **Errors → message box** | An unfinished or failing method never crashes the app. |

---

## 👥 Contributors

<!-- Fill in when everyone has finished their part. -->

| Name | GitHub |
|---|---|
| _to be added_ | _to be added_ |
| _to be added_ | _to be added_ |
| _to be added_ | _to be added_ |
| _to be added_ | _to be added_ |

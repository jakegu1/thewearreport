# Methodology

This page explains how every number on The Wear Report is made, how sure it is, and what it does
not show. The aggregate data is published in the engine repository. Changes are listed at the end.

## In short

- **Who is counted:** people seen on London's public traffic cameras (TfL JamCam) in daylight. The
  detector counts everyone it finds at least 31 pixels tall. Each sweep of the cameras is counted
  separately, so one person can appear in several sweeps.
- **What is measured automatically:** how many people are out at each temperature, and open
  umbrellas (umbrella figures are not shown until they have been checked in rain).
- **What is checked by hand:** whether a person's outermost layer is a coat or jacket, and whether
  their legs are bare. A person looks at crops of people at least 46 pixels tall and answers yes,
  no or "can't tell". On the site, "checked by hand" means judged yes or no. These answers are the
  only source of the coat and bare-legs percentages.
- **When a percentage appears:** only after at least 200 people have been checked by hand, in at
  least 10 spot checks on at least 5 different days, for that temperature band. Before that, pages
  show how many people have been checked so far.

## What we measure

For each sweep of London's traffic cameras we record:

- **People:** the people the detector finds that are at least 31 pixels tall in the camera's
  352×288 image (our "near-field" people; see the limits below).
- **Umbrellas:** open umbrellas the detector finds. The figure is umbrellas per person, not the
  share of people holding one, because two people can share an umbrella.
- **Weather:** temperature, feels-like temperature and precipitation from the Met Office hourly
  forecast for central London nearest the sweep.

From spot checks we record, for each person shown:

- **Outer layer:** yes if the outermost layer is a coat or jacket that opens at the front and has
  sleeves (overcoats, puffer jackets, raincoats, blazers, denim, leather and fleece jackets); no if
  it is a T-shirt, shirt, sweater, cardigan, hoodie (with or without a zip) or a sleeveless vest;
  "can't tell" otherwise.
- **Bare legs.** Yes for shorts or a short skirt.
- **Open umbrella.** The reviewer also records whether the person appears to be holding one. Checking a person and checking whether a detected umbrella is real answer different questions.

We do not measure anything finer (colours, brands, sleeve length). At this image size it is not
reliable.

## How the numbers are made

| Step | What happens |
|---|---|
| Cameras | The current list of TfL JamCam cameras is downloaded every sweep; only cameras TfL lists as available are used. |
| Fetch | The latest still from each camera is downloaded into memory. A camera that fails is counted and skipped. |
| Detect | YOLOX-m (Apache-2.0) runs on CPU and finds people and umbrellas. |
| Count | People at least 31 pixels tall are counted. Sweeps that start when the sun is more than 6° below the horizon are not counted. |
| Weather | Each sweep is joined to the Met Office hourly forecast nearest to it. |
| Spot checks | A reviewer looks at detections at least 46 pixels tall on their computer. They can reject a detection or mark each attribute yes, no or unclear. |
| Join | Each spot check takes the temperature of the counted sweep that started closest to it, within 20 minutes. Spot checks with no such sweep are left out. |
| Publish | The site groups observations by temperature. Clothing percentages use human answers alone. The public repository also includes individual spot-check answers and box heights. |

Since 4 October 2026, spot checks start between 09:30 and 15:00 London time, at most four a day and
at least 30 minutes apart. Four earlier pilot spot checks (30 September to 2 October 2026) started
between 09:32 and 17:21 London time and are included. Pages that show a percentage list how many
spot checks were made at each hour of the day.

## How sure are the percentages?

- Every number is shown with its sample size, date range and source.
- Coat and bare-legs percentages come with a 95% interval: a Wilson interval computed on an
  effective sample size that allows for differences between spot checks. From 4 October 2026,
  spot checks on the same London day are grouped together, because they share the same weather and
  the same crowd.
- When the intervals of two neighbouring temperature bands overlap, the page says the difference is
  not clear.
- Below the minimum (200 people, 10 spot checks, 5 days), no percentage is shown. Nothing is
  imputed, padded or estimated.

## What the percentages do and do not show

- **Only people whose clothing could be seen.** Many crops are too small or blurred to judge, and
  those people are left out. In London spot checks from 30 September to 4 October 2026, 69 of 175
  people (39%) could be judged for an outer layer. If people in coats were easier or harder to judge
  than others, the percentage would lean one way.
- **One person checks.** All answers so far come from one person following the written rules above.
  On 4 December 2026, the same reviewer assessed four of 40 London crops a second time, without being told which ones were repeated. Three were marked “coat or jacket” both times. One was excluded both times. None of the four was initially marked “no coat or jacket” or “unclear.” This small check gives limited evidence about consistency across categories.
- **Near the camera, on roads.** Traffic cameras watch roads, so people close to the camera are
  over-represented and distant people are missed. Detection depends on distance, not clothing, so
  this should change the counts more than the shares.
- **London only.** Clothing at a given temperature differs between cities and cultures. Every page
  says where its data comes from.
- **A forecast for one point.** The temperature is the Met Office hourly forecast for central
  London, not a measurement at each camera.

## How accurate are the counts?

- **Detection precision:** one person judged, box by box, whether each near-field box (at least 31
  pixels tall) was a person. In London, in three sessions on 28–29 September 2026 (two in daylight,
  one at dusk, none in rain), 207 of 208 judged boxes were people (99.5%; 95% lower bound 97.3%); 47
  more could not be judged. Target: at least 90%; below 85% raises an alert. We have not yet reached
  the 300 boxes, including rain, that we planned before launch. We plan to re-check 100 boxes a
  month (first by 31 October 2026) and after every change to the detector.
- **Umbrellas:** to be checked during rain (at least 30 umbrellas) before umbrella figures appear.
- **Automatic clothing labels.** Our first four London clothing checks took place on 30 September and 1 October 2026. We compared crops with both a human and a Qwen3-VL answer. Across all recorded heights, including one night session, the model gave a definite answer on 97 of 132 crops where the reviewer could not tell whether the person wore a coat or jacket. Among daylight observations at least 46 pixels tall with a clear human answer, the reviewer agreed with 9 of 14 model calls of a coat or jacket. These counts describe that early test. Further comparisons followed. We use only human answers for the clothing percentages.

## Privacy

1. Sweeps and ordinary window-mode spot checks keep camera images in memory. The separate file viewer uses a temporary review directory and removes it on normal exit. A forced shutdown can leave files behind. No camera media belongs in logs, caches, CI artifacts, git or analytics services.
2. No face detection, face recognition, re-identification, or tracking of anyone across frames.
3. Camera images and crops are never published. The public [spot-check files](https://github.com/jakegu1/thewearreport/tree/main/spotchecks) include session start times, detection heights in pixels and labels. In clothing checks we publish the human answers for each retained observation and model answers where available. The rows are sorted by height and answers. Some files give separate per-camera counts of detections shown, rejected and clear enough to assess for outerwear. Those totals are listed by camera ID in London and by still-image URL in Calgary. No camera identifier appears in an individual answer row.
4. In multiple sessions in London and Calgary, separate from the private Calgary queue, a person labelled the crops first. Our software then sent crops centred on individual detections to Qwen3-VL, an open-weights model hosted by DeepInfra. A crop can include background and nearby people. [DeepInfra’s terms](https://deepinfra.com/terms) describe a zero data retention policy for models it hosts and list exceptions in section 7(b). A separate local model can check whether a detection shows a person. The tool refuses live checks in CI.

CI enforces rule 1 for sweeps: a static check blocks image-writing calls in the engine, and an
end-to-end test runs a full sweep against a local fake camera server and checks that no image bytes
are left anywhere. The detector's runtime has its telemetry switched off.

## Sources and attribution

- Camera images: Transport for London JamCam feed. Powered by TfL Open Data.
- Weather (UK): Met Office Weather DataHub. Powered by Met Office data.
- Weather (US visitors, home page forecast): National Weather Service (public domain).
- Detector: YOLOX by Megvii, Apache-2.0.
- Data: sweep totals and spot-check answers are published in the engine repository.

## Changelog

- 2026-10 — Coat and bare-legs percentages come from hand spot checks only (one person, written
  rules, crops at least 46 pixels tall); display rule set to 200 people, 10 spot checks and 5 days.
  We tested a vision model and kept it out of the clothing percentages. Counts are described as detections per
  sweep; the weather is a forecast.
- 2026-09 — Detection precision measured by hand: 207 of 208 near-field boxes were people. Counts
  limited to people at least 31 pixels tall.
- 2026-09 — Detector switched from YOLOX-s to YOLOX-m after a same-frame comparison.
- 2026-09 — Method drafted; feasibility tested with two full sweeps.

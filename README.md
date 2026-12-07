# Rolling shutter calibration with an LED panel

This repository provides two tools for estimating a rolling shutter camera's
line delay with an LED panel: an interactive MATLAB tool and a mostly automatic
Python tool. The Python method corrects lens distortion and camera–panel
misalignment using an additional image with all LEDs on.

## Research use and citation

This repository was used for **“Automated rolling shutter calibration with an
LED panel”** by Jianzhu Huai, Yuan Zhuang, Binliang Wang, Chongyang Zhang, Yuxin
Shao, Jicheng Tang, and Alper Yilmaz, *Optics Letters*, 48(4), 847–850, 2023.
[DOI: 10.1364/OL.474375](https://doi.org/10.1364/OL.474375) ·
[Publisher page](https://opg.optica.org/ol/abstract.cfm?uri=ol-48-4-847).

Please cite the paper when using the method or code in your research:

```bibtex
@article{Huai2023RollingShutter,
  author  = {Huai, Jianzhu and Zhuang, Yuan and Wang, Binliang and Zhang,
             Chongyang and Shao, Yuxin and Tang, Jicheng and Yilmaz, Alper},
  title   = {Automated rolling shutter calibration with an {LED} panel},
  journal = {Optics Letters},
  year    = {2023},
  volume  = {48},
  number  = {4},
  pages   = {847--850},
  doi     = {10.1364/OL.474375}
}
```

## Line delay and frame readout time

A rolling shutter camera reads successive image rows at staggered times. Let `d`
be the delay between successive rows and `h` the image height. The time between
reading the first and last rows is:

```text
r = (h - 1) * d
```

Some existing output messages use the approximation `h * d` for readout time.
Use the line delay and the appropriate image height when comparing results
across conventions, resolutions, or cropped images.

## Required devices and data collection

- A camera that can lock focus on the LED panel. Adjustable exposure is strongly
  recommended.
- An LED panel with a known column illumination time, such as the
  [Image Engineering LED Panel][led-panel].
- For the automatic method, an image with all LEDs on and an image with columns
  flashing in sequence, captured with the same camera settings and camera–panel
  pose.

Keep the camera stationary and aimed roughly at the center of the panel. For the
interactive method, align the camera axes with the panel and use images with
little lens distortion. The automatic method estimates the relative pose and an
approximate lens model from the LED centers in the all-on image.

As a starting point, use an exposure duration of about 1/10 to 1/15 of the
expected frame readout time. Set the LED column illumination time close to or
shorter than the exposure duration so that the slanted bright bands remain
narrow. Long exposures, for example 10 ms, can cause blooming and make the bands
difficult to detect.

## Automatic estimation with Python

The paper's implementation is
[python/interpret_line_delay.py](python/interpret_line_delay.py). It extracts
LED centers, estimates the projection model, rectifies the images, and estimates
line delay from the slanted LED bands.

The code uses Python 3, NumPy, SciPy, and OpenCV with GUI support. Supporting
visualization code also uses Matplotlib. **The current entry point imports
`RosbagManager` unconditionally, so ROS 1's `rosbag` and `cv_bridge` must be
importable even when processing ordinary images or video.** Run it in an
environment with those ROS dependencies available.

From the repository root, inspect the available arguments with:

```bash
python3 python/interpret_line_delay.py --help
```

For a pair of your own images, for example with a 1 ms LED column illumination
time:

```bash
python3 python/interpret_line_delay.py \
  --frame_pair /path/to/all_leds_on.png /path/to/rolling_leds.png \
  --led_time 1.0
```

For a video containing both panel modes:

```bash
python3 python/interpret_line_delay.py \
  --video /path/to/panel.mp4 \
  --led_time 1.0 --frame_all_led_on 5 --frame_rolling_led 10
```

Replace the example paths, timing, and LED illumination duration with your
recording's values. `--led_time` is in **milliseconds**; `--frame_all_led_on`
and `--frame_rolling_led` are timestamps in **seconds**. Frame-index
alternatives are `--frame_all_led_on_id` and `--frame_rolling_led_id`.

If no region of interest is supplied, drag a box around the LED grid and press
`q` to continue. You can instead pass `--roi TOP LEFT BOTTOM RIGHT`. Use
`--debug` and `--debug_dir /path/to/output` for diagnostic images. Results are
written to `line_delay_led.log` in the output directory; logged line delays are
in **microseconds**. Logs include input paths and command-line settings, so
review them before sharing.

The `data/` directory contains example images; the command examples above
require your own matching image pair or video.

## Interactive estimation with MATLAB

Use MATLAB with the Image Processing Toolbox for interactive line drawing. Add
`matlab/` to the MATLAB path, prepare a directory of JPEG images, and create an
output directory:

```matlab
addpath('matlab');
imageDir = '/path/to/jpeg_images';
outputDir = '/path/to/output';
if ~exist(outputDir, 'dir'), mkdir(outputDir); end
t_led = 1.0;       % LED column illumination time in milliseconds
led_gap_px = 60;   % Approximate spacing between LED columns in pixels
computeRsSkewOnImages(imageDir, outputDir, t_led, led_gap_px);
```

Select **Draw lines**, draw two slanted band boundaries, and then draw left and
right lines through the centers of two LED columns. Adjust the lines as needed
and use **Save and Next** to save the result. An optional `homography.txt` in
the image directory supplies the homography correction used by the interactive
tool.

For an aligned, undistorted image, let `m` be the average slope `dy/dx` of the
slanted lines, `w` the horizontal distance in pixels between columns `i` and
`j`, and `c = j - i` the number of LED time steps. The timing relation is:

```text
d = c * t_led / (m * w)
r = (h - 1) * d
```

The legacy MATLAB variable `t_r` stores line delay in the same time unit as
`t_led`, so the saved value is in milliseconds when `t_led` is in milliseconds.
The current GUI multiplies line delay by 1000 while labeling it as milliseconds;
that displayed number is in microseconds for the example above.

## Limitations and possible improvements

- Selecting the LED region is usually manual. Automatic localization can
  struggle with extraneous rows of LEDs.
- The projection model is `[u, v] = K(f, c_x, c_y) * pi(R * X + p, k_1)`.
  Estimating `c_x` and `c_y` can be unstable and crop the LED region. The
  [radialpose package](https://github.com/vlarsson/radialpose) is a possible
  direction for improvement.
- The detector combines MSER and heuristics. Refining circle centers with
  OpenCV's circle-grid detector may improve localization.
- The earlier Google ITS approach relies on detecting the largest LED cluster
  and can fail under long exposure or overexposure.

Related reference: Hartley and Kang, “Parameter-free radial distortion
correction with center of distortion estimation,” *IEEE Transactions on Pattern
Analysis and Machine Intelligence*, 29(8), 1309–1321, 2007.
[DOI: 10.1109/TPAMI.2007.1147](https://doi.org/10.1109/TPAMI.2007.1147).

## License and release preparation

The original code in this repository is licensed under the
[BSD 3-Clause License](LICENSE) (`BSD-3-Clause`). Third-party material retains
its applicable license terms. Before publishing, confirm redistribution terms
for `python/homography.py`, its linked sources, and sample images, and retain
the relevant copyright and attribution notices.

Review every branch and its Git history before publication, including
author/committer email addresses and old local dataset paths. Updating source
files or `.gitignore` does not remove information from existing commits. Keep
private recordings, ROS bags, local configuration, and generated logs out of
future commits, and review metadata and visible content in any new sample
images.

To migrate, create an empty GitHub repository, add it as a separate `github`
remote, and push only the reviewed release branch. Follow
[GitHub's import instructions][github-import]. If historical personal
information should remain private, use a reviewed source snapshot in a new
repository, preserving attribution and license notices, or follow
[GitHub's history-cleanup instructions][history-cleanup].

[led-panel]:
  https://www.image-engineering.de/products/equipment/measurement-devices/900-led-panel
[github-import]:
  https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github
[history-cleanup]:
  https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository

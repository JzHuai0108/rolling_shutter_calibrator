# Tools to estimate rolling shutter (RS) skew with a LED panel.
We provide two tools to estimate the RS skew of a RS camera with a LED panel,
an interactive tool developed in matlab, and an almost automatic tool developed in python.

The rolling shutter skew can be described by the frame readout time or 
the inter-line delay.
Since the RS camera reads out rows at staggered times, each row / line is read out 
with a constant delay to its previous one. 
The constant delay between rows is line delay d.
Frame readout time r is the duration to read out all rows of an image.
Suppose the image has a height h, then r = (h-1) * d.

The interactive tool requires that the camera and the LED panel are well aligned and 
the camera images have little distortion due to the lens.
The user depicts one or two slanted line caused by the RS effect on an image of the LED panel which runs in RS mode, 
then the RS skew parameter can be obtained.

The automatic tool deals with misaligned camera and the LED panel and the lens distortion.
But to deal with misalignment and distortion, it requires an extra image with all LED lights on.
With this extra image, the tool can correct these nuisance effects and then 
process an image of the LED panel running in RS mode to obtain the RS skew parameter.

Both of these tools require that the camera can lock its focus at an area of interest, in this case, the LED panel.
It is highly desirable that the camera can adjust its exposure duration becuase 
a default long exposure time, say 10 ms, may lead to the blooming effect and difficulty to find out the slanted line.

The how-to of these two tools are described next.

## Required devices
* A camera that can lock focus on an area of interest, e.g., the rear camera on a smartphone with the preinstalled camera app.
* A LED panel, e.g., [the LED panel V4]((https://www.image-engineering.de/products/equipment/measurement-devices/900-led-panel) 
by image engineering.


## Interactive RS skew estimation

### Data collection
For a reported rolling shutter skew, t_r, the application is recommended to capture frames at 
exposure time about (1/10 - 1/15) * t_r so as to ensure accuracy.

For a specified exposure time, the duration of LED flashing time is recommended to be similar to or smaller than the exposure time, 
so the slanting LED band will be narrow. In the case that exposure time is equal to the LED flashing time,
the LED band will be about two LED lights wide.

### RS skew calculation
The principle to estimate the rolling shutter skew is that 
the elapsed time represented by number of lit LED columns is 
equal to that of the corresponding frame read out time.

### Assumptions
* The camera view is parallel to the LED panel and its x and y axes are aligned with those of the LED panel.

To solve for the rolling shutter skew, we need the following variables: 
m: slope caused by the rolling shutter effect
c: number of LED time steps, i.e., lit LED columns - 1
w: width of the lit LED columns in pixels
H: height of the image in pixels
t_led: amount of time a column of LEDs is lit for
t_r: frame readout time

t_r / H * m * w = c * t_led
thus,
t_r = c * t_led * H / (m * w)

### Interactive drawing
Run the matlab script.
Delineate slope line 1
Delineate slope line 2
Delineate left line through the centers of one column, say i at pixel pi in x
Delineate right line through the centers of another column, say j at pixel pj in x
The average slope of these two slope lines is m.
t_r = t_led * (j - i) * H / (m * (pj - pi))


## Automatic RS skew estimation

### Background Google ITS automatic detection and computation
python script calling opencv2 methods
The method is imprecise and does not work for long exposure time when 
overexposure prevent successful detection of the largest LED cluster.

### Our method with careful image processing
The method is described in our optics letters paper, the main function is in interpret_line_delay.py.
The basic assumption is that the camera is roughly looking at the center of the LED panel.
The method will calculate the relative pose between the LED panel and the camera, and an approximated distortion and perspective model 
for the camera based on detected circle blobs in one image.
The method is described in the [paper](https://opg.optica.org/ol/abstract.cfm?uri=ol-48-4-847).

### TODO
1. The current method requires an region of interest of circles. This is usually manually drawn on the image. 
We also provide an automatic approach, but this may not work well when there are extraneous rows of LED lights on the panel.
2. The current projection model is 
```
[u, v] = K(f, c_x, c_y) * \pi (R * X + p, k_1) 
```
where f, c_x, c_y, k_1 are the projection and distortion parameters, and R, p are the relative pose.
The solution of c_x and c_y are often unstable, resulting in the region of interest of circles being cropped.
I think the radial distortion absolute pose package can solve this problem with good stability.
see https://github.com/vlarsson/radialpose

3. Improve the blob detector. We currently develop a pipeline combining the MSER blob detector 
and a set of heuristics to identify the LEDs on the panel. To enhance circle center localizations,
we may use opencv findCircleGrid after MSER.


[1] Hartley and Bing, Parameter-free radial distortion correction with center of distortion estimation, TPAMI 2007.


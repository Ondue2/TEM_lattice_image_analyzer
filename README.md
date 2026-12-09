# TEM_lattice_image_analyzer

## Intrudoction

This code is designed to extract atomic positions and intensities from TEM images of lattice structures (assuming periodicity) using Jupyter Lab.

This code includes an interactive platform leveraging `ipympl` `ipywidgets` packages for preprocessing a TEM image.

This code is tested using `python=3.13`.

Required packages: `numpy` `scipy` `matplotlib` `scikit-image` `tensorflow` `ipympl` `ipywidgets` `hyperspy` 

## Model

To fit atomic intensities, this code uses double-Gaussian model, consitutiting one isotropic Gaussian function and the other anisotropic Gaussian function.

$$
I_{\mathrm{atom}} =
A_{\mathrm{iso}}\exp\left(
-\frac{(x-x_0)^2+(y-y_0)^2}{2\sigma_{\mathrm{iso}}^2}
\right)
+
A_{\mathrm{aiso}}\exp\left(
-\frac{(x'-x_0')^2}{2\sigma_x^2}
-\frac{(y'-y_0')^2}{2\sigma_y^2}
\right),
$$

where

$$
\begin{aligned}
x' &= x\cos\theta + y\sin\theta, \\
y' &= -x\sin\theta + y\cos\theta.
\end{aligned}
$$

The Gaussian widths are asymmetric for the anistropic Gaussian function, as follows.

$$
\sigma_x =
\begin{cases}
\sigma_{x+}, & \text{for } x-x_0 \geq 0 \\
\sigma_{x-}, & \text{for } x-x_0 < 0
\end{cases}
\qquad
\sigma_y =
\begin{cases}
\sigma_{y+}, & \text{for } y-y_0 \geq 0 \\
\sigma_{y-}, & \text{for } y-y_0 < 0
\end{cases}
$$

Consequntly, there are 10 fitting parameters $(x_0, y_0, A_{\mathrm{iso}}, A_{\mathrm{aiso}}, \sigma_{\mathrm{iso}}, \sigma_{x+}, \sigma_{x-}, \sigma_{y+}, \sigma_{y-}, \theta)$ for each atom.

The isotropic Gaussian function stands for fitting a peak profile of an atom and the anisotropic Gaussian function stands for complementing it by generating intensities for distroted shapes, additional background signals between atoms, ect., which often appear in TEM images.

## Workflow

The workflow of this code is following.

(1) Preprocessing TEM image with interactive widgets (intensity modulation, rotation, clip)
(2) Optimizing lattice constants and define unitcell window
(3) Optimizing atomic positions and intensities in the unitcell
(4) Optimizing atomic positions and intensities in the image





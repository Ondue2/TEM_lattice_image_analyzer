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

(1) Preprocessing TEM image with interactive widgets (intensity modulation, rotation, clip) <br>
(2) Optimizing lattice constants and define unitcell window <br>
(3) Optimizing atomic positions in the unitcell and the Gaussian parameters <br>
(4) Optimizing atomic positions in the image and the Gaussian parameters <br>

For tutorial, there is a TEM image of Fe<sub>3</sub>GaTe<sub>2</sub> in `Example image/`. The notebook file `TEM_lattice_image_analyzer_v3.ipynb` was preset for this image. `TEM_lattice_image_analyzer_v3.ipynb` has multiple cells and following subsection will explain each cell. Some cell might contatin a line #_______________________ . In this case,  you only need to care about the upper part of the line. If there is no such line, you do not need to care about anything but just run the cell. Names of some cell end with "-cp". This means check point and you can start from the cell without running previous cell again except cell1 (all results from the previous cells are saved). 

### Cell1: Import modules and TEM image

**Variables**

`sample`: The name of sample. A directory with name `sample` will be created and all results from this notebook will be saved there. <br>
`file_name`: A directory of target TEM image. <br>


## Acknowlege

The Fe<sub>3</sub>GaTe<sub>2</sub> single crystal for tutorial image was grown by Dr. Vadym Kulichenko at the National High Magnetic Field Laboratory (Tallahassee, USA). The tutorial TEM image was obtained using TEM facility of the National High Magnetic Laboratory (Tallahassee, USA) by Dr. Yan Xin at the National High Magnetic Field Laboratory (Tallahassee, USA).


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
\right)
$$

where

$$
\begin{pmatrix}
x' \\
y'
\end{pmatrix}
=
\begin{pmatrix}
\cos\theta & \sin\theta \\
-\sin\theta & \cos\theta
\end{pmatrix}
\begin{pmatrix}
x \\
y
\end{pmatrix}
$$

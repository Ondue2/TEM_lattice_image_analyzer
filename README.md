# TEM_lattice_image_analyzer

## Introduction

This code is designed to extract atomic positions and intensities from TEM images of lattice structures (expecting periodicity) using JupyterLab.

This code includes an interactive platform utilizing `ipympl` `ipywidgets` packages for preprocessing a TEM image.

This code is tested using `python=3.13`.

Required packages: `numpy` `scipy` `matplotlib` `scikit-image` `tensorflow` `ipympl` `ipywidgets` `hyperspy` 

## Model

To fit atomic intensities, this code uses a double-Gaussian model consisting of one isotropic Gaussian function and one anisotropic Gaussian function.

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

The Gaussian widths are asymmetric for the anisotropic Gaussian function, as follows.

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

The isotropic Gaussian function stands for fitting a peak profile of an atom, and the anisotropic Gaussian function stands for complementing it by generating intensities for distorted shapes, additional background signals between atoms, etc., which often appear in TEM images.

## Workflow

The workflow of this code is following.

(1) Preprocessing the TEM image with interactive widgets (intensity modulation, rotation, clip) <br>
(2) Optimizing lattice constants and defining the unit cell window <br>
(3) Optimizing atomic positions in the unit cell and the Gaussian parameters <br>
(4) Optimizing atomic positions in the image and the Gaussian parameters <br>

For the tutorial, there is a TEM image of Fe<sub>3</sub>GaTe<sub>2</sub> in `Example image/`. The notebook file `TEM_lattice_image_analyzer_v3.ipynb` was preset for this image. `TEM_lattice_image_analyzer_v3.ipynb` has multiple cells, and the following subsection will explain each cell. Some cell might contatin a line #_______________________ . In this case,  you only need to care about the upper part of the line. If there is no such line, you do not need to care about anything but just run the cell. Names of some cells end with "-cp". This means checkpoint, and you can start from the cell without running the previous cells again, except cell1 (all results from the previous cells are saved). 

### Cell1: Import modules and TEM image

**Variables**

`sample`: The name of the sample. A directory with the name `sample` will be created, and all results from this notebook will be saved there. <br>
`file_name`: The directory of the target TEM image. <br>

### Cell2: Clip intensity-cp

<img width="1242" height="683" alt="image" src="https://github.com/user-attachments/assets/483f486a-b98f-467a-b130-f98716711559" />

In this cell, you can clip the intensity of the image. You can set the lowest and highest intensities interactively by using the slider, which will be displayed as the left and right red lines on the intensity histogram (the left panel), respectively. The intensity of the image will be normalized to have 0 as a minimum value and 10 as a maximum value within the selected intensity range. Hit the `Update image` button and the image with normalized intensity will show up on the right panel. Hit the `Save image` button to save the image so that the image can be used in the following cells.

### Cell3: Align image manually-cp

<img width="1239" height="589" alt="image" src="https://github.com/user-attachments/assets/49b8eb29-899f-4c2c-a842-d30f05f3d503" />

In this cell, you can rotate the image to align it using `Angle` slider. There is an adjustable horizontal line (using `H-line` slider) as a reference line to compare. Hit the `Save image` button to save the image so that the image can be used in the following cells.

### Cell4: Crop image-cp

<img width="1228" height="631" alt="image" src="https://github.com/user-attachments/assets/5f22b211-1c12-4613-9ab7-11c35eaea886" />

In this cell, you can crop the image using the sliders. Hit the `Update image` button and the cropped image will show up on the right panel. Hit the `Save image` button to save the image so that the image can be used in the following cells.

### Cell5: Set and check Lattice parameter-cp

**Variables**

`len_pix`: Length of a pixel in angstrom <br>
`x_lattcie_constant`: Lattice parameter along the lateral direction <br>
`y_lattcie_constant`: Lattice parameter along the vertical direction <br>
`x_factor`: Multiplying factor to `x_lattcie_constant` <br>
`y_factor`: Multiplying factor to `y_lattcie_constant` <br>

For `x_factor` and `y_factor`, they could be projection factors of the TEM image. For example, if the sample is cut to have a normal vector along the (110) direction, and the structure is hexagonal, the projection factor is $\sqrt{3}/2$ for the lattice constants _a_ and _b_. The lateral and vertical size of a grid cell is then calculated as `x_lattcie_constant`\*`x_factor` and `y_lattcie_constant`\*`y_factor`, respectively. With the size of the grid cell, a grid is generated to fill the image with some margins, as follows. 

<img width="520" height="477" alt="image" src="https://github.com/user-attachments/assets/f06741e4-8c7f-489a-9d49-8a1c6effe2b7" />

Therefore, the code has lattices, which are the coordinates of the upper-left corners of the grid cells. The lattices can also be defined by (row, col) indices. The output of this cell also displays how similar the images in each grid cell are. First, it displays the average intensities across all grid cells. 

<img width="179" height="500" alt="image" src="https://github.com/user-attachments/assets/874bc77b-5f43-41cb-85db-f7abaaf4c867" />

If the intensity profiles differ greatly between grid cells, the image will be blurred. It also plots three curves as follows.

<img width="938" height="342" alt="image" src="https://github.com/user-attachments/assets/d1494f5d-72d9-4011-95de-8075bb2533c9" />

The left, middle, and right panels show how the lateral size of the grid cell, the vertical size of the grid cell, and "sliding" capture the image (displaying overlapped curves in the good case). Here, "sliding" means lateral displacements between rows, which is useful for capturing sliding between layers in layered materials. These three parameters will be optimized in the following cell. 

### Cell6: Optimize lattice parameters-cp

Optimize the lateral and vertical sizes of the grid cell and "sliding". It prints out the optimal values of these three parameters and also displays the same plot as **Cell5: Set and check Lattice parameter-cp**. The unit cell intensity should look clearer, and the curves should overlap more.

### Cell7: Adjust offsets for unitcell-cp

<img width="1203" height="648" alt="image" src="https://github.com/user-attachments/assets/3a9c4eb3-f187-42f5-9d22-48130e269c94" />

This cell allows you to adjust atomic arrangement by offsetting using `X offset` and `Y offset` sliders. Hit the `Save image` button to save the image so that the image can be used in the following cells.

### Cell8: Select positions in unitcell-cp

**Variables**

`atom_name_list`: You should put the names of the atoms in the unit cell. I recommend assigning one atom in the unit cell to one name, but you can assign multiple atoms to one name. <br>

For each name, you are prompted to click the peak or center positions of atomic intensities in the unit cell image, as follows.

<img width="590" height="669" alt="image" src="https://github.com/user-attachments/assets/04b80e86-4983-4221-b816-8c0e9345de85" />

Using the drop-down menu, you can select the atom type that you defined in `atom_name_list`. You can use `Undo` button to undo your click. Hit the `Save` button to save the coordinates so that the coordinates can be used in the following cells.

### Cell9: Correct atomic positions with peak finder-cp

**Pad and pad size**

<img width="592" height="624" alt="image" src="https://github.com/user-attachments/assets/dc93f2ed-f229-45f8-884d-32fefa02a9b9" />

Pad and pad size are used multiple times in this code. Pad is defined with a center pixel and pad size. Pad size is an integer and defines a square surrounding area from the center pixel, as shown above. This cell uses pad to find peaks within the areas defined by pad. First, you are prompted to input pad sizes for each atom, as follows.

<img width="487" height="228" alt="image" src="https://github.com/user-attachments/assets/03b35154-3193-4c79-bb4b-ae63da1d2845" />

Given the pad sizes, pads will be generated from the atomic coordinates chosen in **Cell8: Select positions in unitcell-cp**. Since the coordinates are floats and the center pixels should be integers, the coordinates are rounded. If you click the `Find peak` button, the peak finder will find the peaks within the pads and output the number of "none count" for each atom. "none count" means the peak finder couldn't find the peak for the atom. In this case, you might want to adjust the pad size to find the peak. Otherwise, the atomic coordinates chosen in **Cell8: Select positions in unitcell-cp** will be preserved and used as initial positions for optimization. If the pad size is too large, the peak finder might pick up a peak from a nearby atom. In this case, the position of the peak would be far from the original coordinates chosen. If the distance between the peak and the original coordinates is larger than the value of `Threshold`, the count will be output for each atom. The following figure is an example of the output.

<img width="481" height="615" alt="image" src="https://github.com/user-attachments/assets/27baf631-87ad-4ffa-863e-5177eab80fcb" />

Peaks are plotted in the unit cell image. "none count" and the cases exceeding the threshold are printed. Hit the `Save` button to save the coordinates so that the coordinates can be used in the following cells.

### Cell10: Set initial parameters for unit cell optimization-cp

**Variables**

`pad_size`: This pad size is for the pad where the Gaussian intensity is generated. The pad center pixel would be the peak pixel found in **Cell9: Correct atomic positions with peak finder-cp**.
`Overall_Gaussian_width`: Overall Gaussian width (atomic diameter) fed as an initial value.

### Cell11: Unit cell optimization

This cell optimizes atomic positions and the Gaussian parameters for the unit-cell image using gradient descent.

**Variables**

`n_iter`: Number of gradient descent iterations. <br>
`lr_pos`: Learning rate for atomic positions $(x_0, y_0)$. <br>
`lr_param`: Learning rate for the Gaussian parameters $(A_{\mathrm{iso}}, A_{\mathrm{aiso}}, \sigma_{\mathrm{iso}}, \sigma_{x+}, \sigma_{x-}, \sigma_{y+}, \sigma_{y-}, \theta)$. <br>
`print_num`: Print out the loss every `print_num` iterations. <br>
`Max_positional_modul`: Maximum deviation of positions from the peak positions found in **Cell9: Correct positions with peak finder_unit cell-cp** in pixel. <br>
`position_update`: If True, positions will be updated. <br>
`param_update`: If True, the Gaussian parameters will be updated. <br>

I recommend `lr_param` >> `lr_pos` to prevent position overshooting. 

The loss is defined by the intensity difference between the TEM image and the simulated image per pixel (average intensity difference across all pixels).

This cell will output the loss vs. iteration curve, as follows.

<img width="505" height="370" alt="image" src="https://github.com/user-attachments/assets/e3192f2e-2258-4d60-b019-aea1183a86fb" />

The loss typically converges at the order of 1e-2.

If you want to restart the optimization, please run the previous cell, then this cell. If you want to start from previously optimized parameters, please run the following cell and this cell consecutively.

### Cell12: Unit cell optimization result-cp

**Variables**

`marker_size`: Marker size for atomic positions in the unit cell image.

This cell outputs the markers on the optimized atomic positions in the unit cell image as follows.

<img width="227" height="407" alt="image" src="https://github.com/user-attachments/assets/0047ea24-90cc-4a1f-b9c6-1a29ca7fc3dd" />

This cell outputs a comparison between the TEM image and the simulated image for the unit cell.

<img width="539" height="415" alt="image" src="https://github.com/user-attachments/assets/99f1d657-924b-4fc6-bdac-4a620b0f3482" />

This cell outputs optimized parameters, for example, as follows.

<img width="677" height="542" alt="image" src="https://github.com/user-attachments/assets/bc675d37-cc50-4b36-b913-175c94baa02a" />

### Cell13: Generate positions-cp

This cell generates atomic positions for the TEM image. It replicates the atomic positions in the unit cell optimized in **Cell11: Unit cell optimization** into every grid cell, as follows.

<img width="503" height="469" alt="image" src="https://github.com/user-attachments/assets/f6a2cbee-0565-48cb-884c-a803226d115d" />

### Cell14: Correct positions with peak finder-cp

As in **Cell9: Correct atomic positions with peak finder-cp**, you will input pad sizes, threshold, and marker size, and the peak finder will find the peaks near the atomic coordinates generated in **Cell13: Generate positions-cp**. If the system is disordered, the atomic positions of individual unit cells might differ significantly from those optimized in **Cell12: Unit cell optimization result-cp** using the averaged unit cell intensity, leading to incorrect picking of atomic positions by the peak finder even with the best pad size. In this case, you can use pad size = 0 and intentionally make "none count" for all atoms for the problematic atom types to preserve the atomic positions generated in **Cell13: Generate positions-cp**.

### Cell15: Preset for free atom optimization-cp

Tightly crop the TEM image based on the atomic positions. 

### Cell16: Free atom optimization

As in **Cell11: Unit cell optimization**, this cell runs gradient descent, but on all atoms in the analysis window. The **variables** have the same meaning as in **Cell11: Unit cell optimization**. Generally, it takes much longer to get satisfactory convergence than **Cell11: Unit cell optimization**. It might take an hour to overnight, depending on the number of atoms to be analyzed, image quality, and the performance of the computing system.

If you want to restart the optimization, please run the previous cell, then this cell. If you want to start from previously optimized parameters, please run the following cell and this cell consecutively.


## Acknowlege

The Fe<sub>3</sub>GaTe<sub>2</sub> single crystal for the tutorial image was grown by Dr. Vadym Kulichenko at the National High Magnetic Field Laboratory (Tallahassee, USA). The tutorial TEM image was obtained using TEM facility of the National High Magnetic Laboratory (Tallahassee, USA) by Dr. Yan Xin at the National High Magnetic Field Laboratory (Tallahassee, USA).


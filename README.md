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

### Cell8: Select positions in unitcell-cp




## Acknowlege

The Fe<sub>3</sub>GaTe<sub>2</sub> single crystal for the tutorial image was grown by Dr. Vadym Kulichenko at the National High Magnetic Field Laboratory (Tallahassee, USA). The tutorial TEM image was obtained using TEM facility of the National High Magnetic Laboratory (Tallahassee, USA) by Dr. Yan Xin at the National High Magnetic Field Laboratory (Tallahassee, USA).


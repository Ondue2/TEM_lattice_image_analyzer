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
A\left[(1-\eta)\exp\left(
-\frac{(x-x_0)^2+(y-y_0)^2}{2\sigma_{\mathrm{iso}}^2}
\right)
+
\eta\exp\left(
-\frac{(x'-x_0')^2}{2\sigma_x^2}
-\frac{(y'-y_0')^2}{2\sigma_y^2}
\right)\right],
$$

where

$$
\begin{aligned}
x' &= x\cos\theta + y\sin\theta, \\
y' &= -x\sin\theta + y\cos\theta.
\end{aligned}
$$

Consequntly, there are 8 fitting parameters $(x_0, y_0, A, \eta, \sigma_{\mathrm{iso}}, \sigma_{x}, \sigma_{y}, \theta)$ for each atom.

The isotropic Gaussian function stands for a peak profile of the atom, and the anisotropic Gaussian function stands for possible spreading of intensities along a certain axis. The anisotropic Gaussian function can also fit elliptical-shaped intensities from two partially overlapped atoms.

## Workflow

The workflow of this code is following.

(1) Preprocessing the TEM image with interactive widgets (intensity modulation, rotation, clip) <br>
(2) Optimizing lattice constants and defining the unit cell window <br>
(3) Optimizing atomic positions in the unit cell and the Gaussian parameters <br>
(4) Optimizing atomic positions in the image and the Gaussian parameters <br>

For the tutorial, a TEM image of Fe<sub>3</sub>GaTe<sub>2</sub> is in `Example image/`. The notebook file `TEM_lattice_image_analyzer_v3.ipynb` was preset for this image. `TEM_lattice_image_analyzer_v3.ipynb` has multiple cells, and the following subsection will explain each cell. Some cells might contain a line #_______________________. In this case,  you only need to care about the upper part of the line. If there is no such line, you don't need to worry about it; just run the cell. Names of some cells end with "-cp". This means checkpoint, and you can start from the cell without rerunning the previous cells, except cell1 (all results from the previous cells are saved). 

### Cell1: Import modules and TEM image

**Variables**

`sample`: The name of the sample. A directory with the name `sample` will be created, and all results from this notebook will be saved there. <br>
`file_name`: The directory of the target TEM image. <br>

### Cell2: Clip intensity-cp

<img width="1406" height="694" alt="image" src="https://github.com/user-attachments/assets/c21d0858-cd7b-4ec9-b8e7-c39f113c3001" />

In this cell, you can clip the intensity of the image. You can set the lowest and highest intensities interactively using the range slider; they will appear as the left and right red lines on the intensity histogram (the left panel). The image intensity will be normalized to 0 as the minimum and 10 as the maximum within the selected intensity range. Clipping some low-intensity portions is recommended to suppress background noise and reduce the spread of atomic intensities. Click the `Update image` button, and the image with normalized intensity will appear in the right panel. Click the `Save image` button to save the image so you can use it in the following cells.

### Cell3: Align image manually-cp

<img width="1239" height="589" alt="image" src="https://github.com/user-attachments/assets/49b8eb29-899f-4c2c-a842-d30f05f3d503" />

In this cell, you can rotate the image to align it using the `Angle` slider. An adjustable horizontal line (using the `H-line` slider) serves as a reference line for comparison. Click the `Save image` button to save the image so you can use it in the following cells.

### Cell4: Crop image-cp

<img width="1228" height="631" alt="image" src="https://github.com/user-attachments/assets/5f22b211-1c12-4613-9ab7-11c35eaea886" />

In this cell, you can crop the image using the sliders. Click the `Update image` button, and the cropped image will appear in the right panel. Click the `Save image` button to save the image so you can use it in the following cells.

### Cell5: Set and check Lattice parameter-cp

**Variables**

`len_pix`: Length of a pixel in angstrom <br>
`x_lattcie_constant`: Lattice parameter along the lateral direction <br>
`y_lattcie_constant`: Lattice parameter along the vertical direction <br>
`x_factor`: Multiplying factor to `x_lattcie_constant` <br>
`y_factor`: Multiplying factor to `y_lattcie_constant` <br>

For `x_factor` and `y_factor`, they could be projection factors of the TEM image. For example, if the sample is cut to have a normal vector along the (110) direction, and the structure is hexagonal, the projection factor is $\sqrt{3}/2$ for the lattice constants _a_ and _b_. The lateral and vertical size of a grid cell is then calculated as `x_lattcie_constant`\*`x_factor` and `y_lattcie_constant`\*`y_factor`, respectively. Using the grid cell size, a grid is generated to fill the image with margins, as follows. 

<img width="520" height="477" alt="image" src="https://github.com/user-attachments/assets/f06741e4-8c7f-489a-9d49-8a1c6effe2b7" />

Therefore, the code has lattices, which are the coordinates of the upper-left corners of the grid cells. The lattices can also be defined by (row, col) indices. The output of this cell also displays how similar the images in each grid cell are. First, it displays the average intensities across all grid cells. 

<img width="179" height="500" alt="image" src="https://github.com/user-attachments/assets/874bc77b-5f43-41cb-85db-f7abaaf4c867" />

If the intensity profiles differ greatly between grid cells, the image will be blurred. It also plots three curves as follows.

<img width="938" height="342" alt="image" src="https://github.com/user-attachments/assets/d1494f5d-72d9-4011-95de-8075bb2533c9" />

The left, middle, and right panels show how the lateral and vertical sizes of the grid cell and "sliding" capture the image (displaying overlapping curves in the good case). Here, "sliding" means lateral displacements between rows, which is useful for capturing sliding between layers in layered materials. These three parameters will be optimized in the following cell. 

### Cell6: Optimize lattice parameters-cp

Optimize the lateral and vertical sizes of the grid cell and "sliding". It prints out the optimal values of these three parameters and also displays the same plot as **Cell5: Set and check Lattice parameter-cp**. The unit cell intensity should look clearer, and the curves should overlap more.

### Cell7: Adjust offsets for unitcell-cp

<img width="1203" height="648" alt="image" src="https://github.com/user-attachments/assets/3a9c4eb3-f187-42f5-9d22-48130e269c94" />

This cell allows you to adjust the atomic arrangement by offsetting using the `X offset` and `Y offset` sliders. Click the `Save image` button to save the image so you can use it in the following cells.

### Cell8: Unit cell investigator-cp

<img width="1383" height="572" alt="image" src="https://github.com/user-attachments/assets/29b5bb7b-5975-457f-963c-81bdc98695fa" />

In this cell, you can investigate line profiles of the unit cell image by adjusting the sliders. You can figure out which atomic peaks can be resolved, the overall intensity of signals, and how the atomic intensities span.

### Cell9: Select positions in unitcell-cp

**Variables**

`atom_name_list`: You should put the names of the atoms in the unit cell. I recommend assigning one atom in the unit cell to one name, but you can assign multiple atoms to one name. <br>

For each name, you are prompted to click a peak or center position of atomic intensities in the unit cell image, as follows. If two atoms are close, locate their center positions a little bit away from the apparent center position in a way that the two centers are more separated. 

<img width="413" height="631" alt="image" src="https://github.com/user-attachments/assets/c682e77f-be92-4ea4-a45f-4bdd1774267d" />

In the upper left corner, the atom label shows which atom you should pick. You can use the `Undo` button to undo your click. Click the `Save` button to save the coordinates so they can be used in the following cells.

### Cell10: Correct atomic positions with peak finder-cp

**Pad and pad size**

<img width="592" height="624" alt="image" src="https://github.com/user-attachments/assets/dc93f2ed-f229-45f8-884d-32fefa02a9b9" />

Pad and pad size are used multiple times in this code. Pad is defined with a center pixel and pad size. Pad size is an integer and defines a square surrounding area from the center pixel, as shown above. This cell uses pad to find peaks within the areas defined by pad. First, you are prompted to input pad sizes for each atom, as follows.

<img width="522" height="677" alt="image" src="https://github.com/user-attachments/assets/a73dceb7-3d5b-4d75-a08e-468b6b19ff9b" />

Given the pad sizes, pads will be generated based on the atomic coordinates chosen in **Cell9: Select positions in unitcell-cp**. If you click the `Find peak` button, the local maxima will be found within the pads. If some local maxima are found on the pad boundaries, a corresponding message will be printed out, and the original positions will be retained. 

### Cell11: Set initial parameters for unit cell optimization-cp

**Variables**

`pad_size`: This pad size is for the pad where the Gaussian intensity is generated. The pad center pixel would be the peak pixel found in **Cell10: Correct atomic positions with peak finder-cp**.
`Overall_peak_intensity`: Overall intensity of the atomic peak. **Cell8: Unit cell investigator-cp** will help determine this value.
`Overall_Gaussian_width`: Overall Gaussian width (atomic diameter) fed as an initial value. **Cell8: Unit cell investigator-cp** will help determine this value.

### Cell12: Unit cell optimization

This cell optimizes atomic positions and the Gaussian parameters for the unit-cell image using gradient descent.

**Variables**

`n_iter`: Number of gradient descent iterations. <br>
`lr_pos`: Learning rate for atomic positions $(x_0, y_0)$. <br>
`lr_param`: Learning rate for the Gaussian parameters $(A_{\mathrm{iso}}, A_{\mathrm{aiso}}, \sigma_{\mathrm{iso}}, \sigma_{x+}, \sigma_{x-}, \sigma_{y+}, \sigma_{y-}, \theta)$. <br>
`print_num`: Print out the loss every `print_num` iterations. <br>
`Max_positional_modul`: Maximum deviation of positions from the peak positions found in **Cell9: Correct positions with peak finder_unit cell-cp** in pixels. <br>
`position_update`: If True, positions will be updated. <br>
`param_update`: If True, the Gaussian parameters will be updated. <br>

I recommend `lr_param` >> `lr_pos` to prevent position overshooting. 

The loss is defined by the intensity difference between the TEM image and the simulated image per pixel (average intensity difference across all pixels).

This cell outputs the loss vs. iteration curve.

<img width="505" height="370" alt="image" src="https://github.com/user-attachments/assets/e3192f2e-2258-4d60-b019-aea1183a86fb" />

The loss typically converges to the order of 1e-2.

To restart the optimization, run the previous cell, then this cell. To start from previously optimized parameters, run the following cell, then this cell.

### Cell13: Unit cell optimization result-cp

**Variables**

`marker_size`: Marker size for atomic positions in the unit cell image.

This cell outputs markers on the optimized atomic positions in the unit cell image.

<img width="227" height="407" alt="image" src="https://github.com/user-attachments/assets/0047ea24-90cc-4a1f-b9c6-1a29ca7fc3dd" />

This cell compares the TEM image with the simulated image for the unit cell.

<img width="539" height="415" alt="image" src="https://github.com/user-attachments/assets/99f1d657-924b-4fc6-bdac-4a620b0f3482" />

This cell outputs tabulated optimized parameters:

<img width="540" height="634" alt="image" src="https://github.com/user-attachments/assets/e960e8e6-7f67-4191-a430-b6132c45cfc3" />

### Cell14: Generate positions-cp

This cell generates atomic positions for the TEM image. It replicates the atomic positions in the unit cell optimized in **Cell11: Unit cell optimization** into every grid cell, as follows.

<img width="555" height="425" alt="image" src="https://github.com/user-attachments/assets/d758a48d-cd21-4f74-a75b-a1a534b1ac0c" />

### Cell15: Correct positions with peak finder-cp

As in **Cell10: Correct atomic positions with peak finder-cp**, you will input pad sizes and marker size, and the peak finder will find the peaks near the atomic coordinates generated in **Cell14: Generate positions-cp**. For each atom type, the number of cases where the peak is found on the boundaries will be printed out, and the update will be rejected (original position retained). You can also conduct Gaussian smoothing in this cell. Click the `save` button to save the atomic positions and smoothed image.

### Cell16: Correct positions manually-cp-optional

<img width="555" height="480" alt="image" src="https://github.com/user-attachments/assets/9630ce21-f45a-4189-ab7e-83ba2999b6f3" />

In this cell, you can investigate the cases where the peak finding in **Cell15: Correct positions with peak finder-cp** was unsuccessful and manually pick the most plausible peaks. You can choose `pad_size` for the window size you look into. After locating the plausible peak position by clicking on the image, hit the `update` button to save the corrected position. Click the `save` button to save the atomic positions and smoothed image. This is an optional cell. If all peaks are found in the previous cell, you can skip it.

### Cell17: Preset for free atom optimization-cp

Tightly crop the TEM image based on the atomic positions. 

### Cell18: Free atom optimization

As in **Cell12: Unit cell optimization**, this cell runs gradient descent, but on all atoms in the analysis window. The **variables** have the same meaning as in **Cell12: Unit cell optimization**. Generally, it takes much longer to get satisfactory convergence than **Cell12: Unit cell optimization**. It might take an hour to overnight, depending on the number of atoms to be analyzed, image quality, and the performance of the computing system.

To restart the optimization, run the previous cell, then this cell. To start from previously optimized parameters, run the following cell, then this cell.

### Cell19: Free atom optimization results-cp

This cell prints markers on the optimized positions in the TEM image and compares the TEM image with the simulated image.

<img width="513" height="418" alt="image" src="https://github.com/user-attachments/assets/7027e429-2bce-4d6c-9a27-884ded03320d" />
<img width="744" height="371" alt="image" src="https://github.com/user-attachments/assets/754f17b1-6832-4c4f-8305-82706c534da3" />

### Cell20 Cut boundaries

**Variables**

`cut_col`: Number of columns to be cut. The columns will be cut symmetrically from the left and right.
`cut_row`: Number of rows to be cut. Rows will be cut symmetrically from the top and bottom.
`marker_size`: Marker size for atomic positions

Since image boundaries are usually not well optimized, we need to crop them. This cell cuts the image boundary and the corresponding optimized parameters. It prints out the same output as in **Cell18: Free atom optimization results-cp**, but with the cut boundaries.

<img width="395" height="389" alt="image" src="https://github.com/user-attachments/assets/7c64a317-16af-4b59-970a-efbafb6b88c0" />
<img width="702" height="407" alt="image" src="https://github.com/user-attachments/assets/557d1095-5ca2-46a6-ab6e-35678d377804" />

### Data access

You can conveniently access the optimized parameters using the uploaded notebook `Data_Analysis_v1.ipynb`. In the first cell, enter the sample name and run it; it will then remind you of the unit cell, atoms, TEM image, and other useful information.

<img width="692" height="553" alt="image" src="https://github.com/user-attachments/assets/b33a8763-578e-41dd-bd0f-9a9397511df8" />

The following cell explains the variables.

<img width="1455" height="386" alt="image" src="https://github.com/user-attachments/assets/98d66d80-a008-4e97-9339-e04cddc2edd8" />

Remarkably, you can easily sort out the data based on the rows and columns using `pos_sorted' and 'params_sorted`.

## Acknowlege

The Fe<sub>3</sub>GaTe<sub>2</sub> single crystal for the tutorial image was grown by Dr. Vadym Kulichenko at the National High Magnetic Field Laboratory (Tallahassee, USA). The tutorial TEM image was obtained using TEM facility of the National High Magnetic Laboratory (Tallahassee, USA) by Dr. Yan Xin at the National High Magnetic Field Laboratory (Tallahassee, USA).


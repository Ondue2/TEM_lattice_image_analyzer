# -*- coding: utf-8 -*-
"""
Created on Mon Oct 28 14:24:15 2024

@author: Admin
"""

# This is the class for the image rotation and clip

import numpy as np
import math
from matplotlib.patches import Rectangle
from matplotlib.collections import PatchCollection
import tensorflow as tf
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.optimize import differential_evolution, minimize_scalar
from skimage.feature import peak_local_max
import ipywidgets as widgets
from ipywidgets import interact
import copy
import Gaussian_functions_v3 as gf
from scipy.ndimage import rotate, gaussian_filter
from IPython.display import display

def intensity_clipper(TEM_array, cache_dir=None):

    TEM_original = TEM_array.astype(np.float32)
    TEM_clipped = TEM_original.copy()

    min_value = float(np.min(TEM_original))
    max_value = float(np.max(TEM_original))

    counts, bins = np.histogram(TEM_original.ravel(), bins=1000)

    # Intensity slider
    intensity_slider = widgets.FloatRangeSlider(
        min=min_value,
        max=max_value,
        value=[min_value, max_value],
        step=1,
        continuous_update=True,
        description="Intensity:",
        layout=widgets.Layout(width="90%")
    )

    # Initialize figure only once
    with plt.ioff():

        fig, ax = plt.subplots(1, 2, figsize=(15, 5))

        ax[0].stairs(counts, bins, fill=True)
        ax[0].set_xlabel("Value")
        ax[0].set_ylabel("Count")

        low_line = ax[0].axvline(min_value, color="red")
        high_line = ax[0].axvline(max_value, color="red")

        image = ax[1].imshow(
            TEM_clipped, cmap="grey", vmin=0, vmax=10
        )

        ax[1].set_title("Clipped image")

    # Update only the vertical lines
    def update_lines(change=None):

        low_value, high_value = intensity_slider.value

        low_line.set_xdata([low_value, low_value])
        high_line.set_xdata([high_value, high_value])

        fig.canvas.draw_idle()

    intensity_slider.observe(update_lines, names="value")

    # Update button
    update_button = widgets.Button(
        description="Update image",
        button_style="primary",
        icon="refresh"
    )

    def update_image(button):

        low_value, high_value = intensity_slider.value

        if high_value <= low_value:
            return

        # Clip and normalize intensity in place
        np.clip(
            TEM_original,
            low_value,
            high_value,
            out=TEM_clipped
        )

        TEM_clipped[:] -= low_value
        TEM_clipped[:] *= 10 / (high_value - low_value)

        # Update existing image
        image.set_data(TEM_clipped)

        fig.canvas.draw_idle()

    update_button.on_click(update_image)

    # Initial normalization
    update_image(None)

    display(
        intensity_slider,
        update_button,
        fig.canvas
    )

    # Save button
    if cache_dir is not None:

        save_button = widgets.Button(
            description="Save image",
            button_style="success",
            icon="save"
        )

        output = widgets.Output()

        def save_image(button):

            np.save(
                f"{cache_dir}/TEM_intensity_clipped",
                TEM_clipped
            )

            with output:
                output.clear_output()
                print(f"Saved: {cache_dir}/TEM_intensity_clipped")

        save_button.on_click(save_image)

        display(save_button, output)

def rotate_image_manually(TEM_array, cache_dir=None):

    TEM_original = TEM_array.astype(np.float32)
    rotated_im = TEM_original

    current_hline = TEM_array.shape[0] // 2

    angle_slider =widgets.FloatSlider(
            min=-90,
            max=90,
            value=0,
            step=0.01,
            continuous_update=True,
            description="Angle:",
            layout=widgets.Layout(width="90%")
        )

    h_line_slider=widgets.IntSlider(
            min=0,
            max=TEM_array.shape[0] - 1,
            value=current_hline,
            step=1,
            continuous_update=True,
            description="H-line:",
            layout=widgets.Layout(width="90%")
        )

    # Initialize figure only once
    with plt.ioff():

        fig, ax = plt.subplots(1, 1)

        image = ax.imshow(rotated_im, cmap="grey", vmin=0, vmax=10)
        h_line = ax.axhline(y=current_hline, color="red", linewidth=0.8)
        ax.set_title("Rotated image")

    # Update only the vertical lines
    def update_lines(change=None):

        h_line_value = h_line_slider.value
        h_line.set_ydata([h_line_value, h_line_value])
        fig.canvas.draw_idle()

    h_line_slider.observe(update_lines, names="value")

    def update_angle(change=None):

        angle = angle_slider.value

        rotated_im = rotate(TEM_original, angle, order=1, reshape=False)

        image.set_data(rotated_im)
        fig.canvas.draw_idle()

    angle_slider.observe(update_angle, names="value")

    display(
        h_line_slider,
        angle_slider,
        fig.canvas
    )

    # Save button
    if cache_dir is not None:

        save_button = widgets.Button(
            description="Save image",
            button_style="success",
            icon="save"
        )

        output = widgets.Output()

        def save_image(button):

            rotated_im_saved = rotate(TEM_original, angle_slider.value, order=1, reshape=True)

            np.save(
                f"{cache_dir}/TEM_rotated_manually",
                rotated_im_saved
            )

            with output:
                output.clear_output()
                print(f"Saved: {cache_dir}/TEM_rotated_manually")

        save_button.on_click(save_image)

        display(save_button, output)

def crop_image(TEM_array, cache_dir=None):

    TEM_original = TEM_array.astype(np.float32)
    height, width = TEM_original.shape
    im_clipped = TEM_original.copy()

    # Sliders
    vertical_slider = widgets.IntRangeSlider(
        min=0,
        max=height,
        value=[0, height],
        step=1,
        continuous_update=True,
        description="Up / Down:",
        layout=widgets.Layout(width="90%")
    )

    horizontal_slider = widgets.IntRangeSlider(
        min=0,
        max=width,
        value=[0, width],
        step=1,
        continuous_update=True,
        description="Left / Right:",
        layout=widgets.Layout(width="90%")
    )

    # Initialize figure only once
    with plt.ioff():

        fig, ax = plt.subplots(1, 2, figsize=(15, 5))

        ax[0].imshow(TEM_original, cmap="grey", vmin=0, vmax=10)
        ax[0].set_title("Before cropping")

        rect = Rectangle(
            (-0.5, -0.5),
            width,
            height,
            linewidth=1.5,
            edgecolor="red",
            facecolor="none"
        )

        ax[0].add_patch(rect)

        ax[1].set_title("After cropping")
        ax[1].imshow(TEM_original, cmap="grey", vmin=0, vmax=10)

    # Update only the rectangle
    def update_rectangle(change=None):

        up, down = vertical_slider.value
        left, right = horizontal_slider.value

        rect.set_xy((left-0.5, up-0.5))
        rect.set_width(right-left)
        rect.set_height(down-up)

        fig.canvas.draw_idle()

    vertical_slider.observe(update_rectangle, names="value")
    horizontal_slider.observe(update_rectangle, names="value")

    # Update clipped image
    update_button = widgets.Button(
        description="Update image",
        button_style="primary",
        icon="refresh"
    )

    def update_image(button):

        nonlocal im_clipped

        up, down = vertical_slider.value
        left, right = horizontal_slider.value

        if up >= down or left >= right:
            return

        im_clipped = TEM_original[up:down, left:right].copy()

        ax[1].clear()
        ax[1].imshow(im_clipped, cmap="grey", vmin=0, vmax=10)
        ax[1].set_title("After cropping")

        fig.canvas.draw_idle()

    update_button.on_click(update_image)

    display(
        vertical_slider,
        horizontal_slider,
        update_button,
        fig.canvas
    )

    # Save button
    if cache_dir is not None:

        save_button = widgets.Button(
            description="Save image",
            button_style="success",
            icon="save"
        )

        output = widgets.Output()

        def save_image(button):

            np.save(f"{cache_dir}/im_clipped", im_clipped)

            with output:
                output.clear_output()
                print(f"Saved: {cache_dir}/im_clipped")

        save_button.on_click(save_image)

        display(save_button, output)

class lattice_position():
    def __init__(self, x, y, x_off, y_off, len_pix, row, col, sliding):
        
        self.x = x
        self.y = y
        self.x_off = x_off
        self.y_off = y_off
        self.len_pix = len_pix
        self.row = row
        self.col = col
        self.sliding = sliding
        
    def lattices(self):

        x = np.arange(self.col)*self.x/self.len_pix + self.x_off
        y = np.arange(self.row)*self.y/self.len_pix + self.y_off

        X, Y = np.meshgrid(x, y)

        lattices = np.stack([X, Y], axis = 2)

        for i in range(self.row - 1):

            lattices[i+1, :, 0] += self.sliding[i]
        
        return np.round(lattices).astype(int)

    def boxes(self, lattices):

        patches = []

        for i in range(self.row):
            for j in range(self.col):

                x = lattices[i,j][0]
                y = lattices[i,j][1]
                
                patches.append(Rectangle((x, y), self.x/self.len_pix, self.y/self.len_pix))
                
        collection = PatchCollection(patches, edgecolor='red', facecolor = 'none')
        
        return collection

    def overlapping(self, image, lattices):
    
        dy = int(np.round(self.y / self.len_pix))
        dx = int(np.round(self.x / self.len_pix))
    
        height, width = image.shape[:2]
    
        X = (lattices[:, :, 0, None] + np.arange(dx)) % width
        Y = (lattices[:, :, 1, None] + np.arange(dy)) % height
    
        image_array = image[Y[..., :, None], X[..., None, :]]
    
        return image_array, image_array.mean(axis=(0, 1))

def lattice_parameter_tunning(x, y, x_off, y_off, len_pix, row, col, sliding, im_analyzed):

    lat = lattice_position(x, y, x_off, y_off, len_pix, row, col, sliding)
    lattices = lat.lattices()
    image_array, unit_cell_image = lat.overlapping(im_analyzed, lattices)
    
    fig, ax = plt.subplots(1, 3, figsize = (10, 3))
    
    ax[0].set_title("0 row x-scan for x check")
    ax[1].set_title("0 col y-scan for y check")
    ax[2].set_title("0 col x-scan for slidings check")
    
    for i in range(image_array.shape[1]):
    
        image = np.mean(image_array[0, i], axis = 0)
        n_image = image/np.max(image)
        
        ax[0].plot(n_image)
    
    for i in range(image_array.shape[0]):
    
        image = np.mean(image_array[i, 0], axis = 1)
        n_image = image/np.max(image)
    
        ax[1].plot(n_image)
    
    for i in range(image_array.shape[0]):
    
        image = np.mean(image_array[i, 0], axis = 0)
        n_image = image/np.max(image)
    
        ax[2].plot(n_image)
    
    fig, ax =  plt.subplots(1, 1, figsize = (5, 5))
    
    ax.imshow(im_analyzed, cmap = "grey", vmin=0, vmax=10)   
    collection = lat.boxes(lattices)    
    ax.add_collection(collection)
    ax.set_title('TEM image with grid')

    TEM_image_with_grid = fig

    fig, ax =  plt.subplots(1, 1, figsize = (5, 5))
    
    ax.imshow(unit_cell_image, cmap = "grey", vmin=0, vmax=10)
    ax.set_title('Unit cell image')
    
    plt.show()

def extract_curves(image, positions, dx, dy, axis):

    height, width = image.shape[:2]

    X = (positions[:, 0, None] + np.arange(dx)) % width
    Y = (positions[:, 1, None] + np.arange(dy)) % height

    images = image[Y[:, :, None], X[:, None, :]]

    curves = images.mean(axis=axis)

    curves = curves / np.maximum(
        np.max(np.abs(curves), axis=1, keepdims=True),
        1e-12
    )

    return curves

def x_lattice_objective(x, y, x_off, y_off, len_pix, row, col, sliding, im_analyzed):

    x = np.asarray(x).item()

    lat = lattice_position(x, y, x_off, y_off, len_pix, row, col, sliding)
    positions = lat.lattices()[0, :]
    curves = extract_curves(im_analyzed, positions, int(x/len_pix), int(y/len_pix), axis=1)

    return np.square((curves - curves.mean(axis=0)).ravel()).mean()


def y_lattice_objective(y, x, x_off, y_off, len_pix, row, col, sliding, im_analyzed):

    y = np.asarray(y).item()

    lat = lattice_position(x, y, x_off, y_off, len_pix, row, col, sliding)
    positions = lat.lattices()[:, 0]
    curves = extract_curves(im_analyzed, positions, int(x/len_pix), int(y/len_pix), axis=2)

    return np.square((curves - curves.mean(axis=0)).ravel()).mean()


def sliding_objective(sliding_param, x, y, x_off, y_off, len_pix, row, col, im_analyzed):

    lat = lattice_position(x, y, x_off, y_off, len_pix, row, col, sliding_param)
    positions = lat.lattices()[:, 0]
    curves = extract_curves(im_analyzed, positions, int(x/len_pix), int(y/len_pix), axis=1)

    return np.square((curves - curves.mean(axis=0)).ravel()).mean()

def get_optimal_x(x, y, x_off, y_off, len_pix, row, col, sliding, im_analyzed):

    results = differential_evolution(
        x_lattice_objective,
        bounds=[(0.9*x, 1.1*x)],
        args=(y, x_off, y_off, len_pix, row, col, sliding, im_analyzed),
        polish=False
    )

    return results.x[0]

def get_optimal_y(x, y, x_off, y_off, len_pix, row, col, sliding, im_analyzed):
    
    results = differential_evolution(
        y_lattice_objective,
        bounds=[(0.9*y, 1.1*y)],
        args=(x, x_off, y_off, len_pix, row, col, sliding, im_analyzed),
        polish=False
    )

    return results.x[0]

def get_optimal_sliding(x, y, x_off, y_off, len_pix, row, col, sliding, im_analyzed):

    half_period = x / len_pix / 2

    bounds = [(-half_period, half_period)] * (row - 1)

    results = differential_evolution(
        sliding_objective,
        bounds=bounds,
        args=(x, y, x_off, y_off, len_pix, row, col, im_analyzed),
        polish=False
    )

    return results.x

def get_optimal(x, y, x_off, y_off, len_pix, row, col, sliding, im_analyzed):

    optimal_x = get_optimal_x(x, y, x_off, y_off, len_pix, row, col, sliding, im_analyzed)
    optimal_y = get_optimal_y(optimal_x, y, x_off, y_off, len_pix, row, col, sliding, im_analyzed)
    optimal_sliding = get_optimal_sliding(optimal_x, optimal_y, x_off, y_off, len_pix, row, col, sliding, im_analyzed)

    return optimal_x, optimal_y, optimal_sliding


def adjust_offsets(x, y, x_off, y_off, len_pix, row, col, sliding, im_analyzed, cache_dir = None, unitcell_results_dir = None):

    x_off_new = x_off
    y_off_new = y_off

    lat = lattice_position(x, y, x_off, y_off, len_pix, row, col, sliding)
    lattices = lat.lattices()
    _, unit_cell_image = lat.overlapping(im_analyzed, lattices)

    x_off_slider=widgets.FloatSlider(
            min=x_off - unit_cell_image.shape[1]/2,
            max=x_off + unit_cell_image.shape[1]/2,
            step=0.1,
            value=x_off,
            continuous_update=True,
            description="X offset:",
            layout=widgets.Layout(width="90%")
        )

    y_off_slider=widgets.FloatSlider(
            min=y_off - unit_cell_image.shape[0]/2,
            max=y_off + unit_cell_image.shape[0]/2,
            step=0.1,
            value=y_off,
            continuous_update=True,
            description="Y offset:",
            layout=widgets.Layout(width="90%")
        )

    # Initialize figure only once
    with plt.ioff():

        fig, ax = plt.subplots(1, 1)
        image = plt.imshow(unit_cell_image, cmap = "grey", vmin=0, vmax=10)
        plt.title("unit_cell_image")

    # Update unit cell image
    def update_offsets(change=None):

        nonlocal unit_cell_image, lattices

        x_off_new = x_off_slider.value
        y_off_new = y_off_slider.value

        lat = lattice_position(
            x, y, x_off_new, y_off_new,
            len_pix, row, col, sliding
        )

        lattices = lat.lattices()

        _, unit_cell_image = lat.overlapping(
            im_analyzed, lattices
        )

        image.set_data(unit_cell_image)
        fig.canvas.draw_idle()

    x_off_slider.observe(update_offsets, names="value")
    y_off_slider.observe(update_offsets, names="value")

    display(
        x_off_slider,
        y_off_slider,
        fig.canvas
    )
   
    if cache_dir is not None:
        if unitcell_results_dir is not None:

            save_button = widgets.Button(
                description="Save image",
                button_style="success",
                icon="save"
            )
    
            output = widgets.Output()
    
            def save_image(button):
    
                np.save(f"{cache_dir}/lattices", lattices)
                np.save(f"{unitcell_results_dir}/unit_cell_image", unit_cell_image)
    
                with output:
                    output.clear_output()
                    print(f"Saved: {cache_dir}/lattices")
                    print(f"Saved: {unitcell_results_dir}/unit_cell_image")

            save_button.on_click(save_image)
    
            display(save_button, output)

def interactive_line_profile(image):

    image = np.asarray(image)
    height, width = image.shape

    initial_x = width // 2
    initial_y = height // 2

    # Generate sliders
    h_slider = widgets.IntSlider(
        value=initial_y,
        min=0,
        max=height-1,
        step=1,
        description="Horizontal:",
        continuous_update=True,
        layout=widgets.Layout(width="90%")
    )

    v_slider = widgets.IntSlider(
        value=initial_x,
        min=0,
        max=width-1,
        step=1,
        description="Vertical:",
        continuous_update=True,
        layout=widgets.Layout(width="90%")
    )

    # Generate figure
    with plt.ioff():

        fig, ax = plt.subplots(
            1, 3,
            figsize=(15, 5),
            gridspec_kw={"width_ratios": [1, 1, 1]},
            constrained_layout=True
        )

        # Original image
        ax[0].imshow(image, cmap="gray")
        ax[0].set_title("Original image")

        h_line = ax[0].axhline(
            initial_y, color="red", linewidth=1
        )

        v_line = ax[0].axvline(
            initial_x, color="cyan", linewidth=1
        )

        # Horizontal line profile
        h_profile, = ax[1].plot(
            np.arange(width),
            image[initial_y, :],
            color="red"
        )

        ax[1].set_title("Horizontal line profile")
        ax[1].set_xlabel("X (pixel)")
        ax[1].set_ylabel("Intensity")

        # Vertical line profile
        v_profile, = ax[2].plot(
            np.arange(height),
            image[:, initial_x],
            color="cyan"
        )

        ax[2].set_title("Vertical line profile")
        ax[2].set_xlabel("Y (pixel)")
        ax[2].set_ylabel("Intensity")

        # Keep intensity scales consistent
        for axis in ax[1:]:
            axis.set_ylim(image.min(), image.max())
            axis.grid(alpha=0.2)

    # Update horizontal line and profile
    def update_horizontal(change):

        y = h_slider.value

        h_line.set_ydata([y, y])
        h_profile.set_ydata(image[y, :])

        fig.canvas.draw_idle()

    # Update vertical line and profile
    def update_vertical(change):

        x = v_slider.value

        v_line.set_xdata([x, x])
        v_profile.set_ydata(image[:, x])

        fig.canvas.draw_idle()

    # Connect sliders to callback functions
    h_slider.observe(update_horizontal, names="value")
    v_slider.observe(update_vertical, names="value")

    display(
        widgets.VBox([
            h_slider,
            v_slider,
            fig.canvas
        ])
    )

def select_atoms(image, atom_types, cache_dir = None):

    posit_pix = []

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.imshow(image, cmap="grey", vmin=0, vmax=10)
    ax.set_title("Select atomic positions")

    undo_button = widgets.Button(
        description="Undo",
        icon="undo"
    )
    
    atom_indicator = widgets.Label()
    atom_indicator.value = atom_types[0]

    markers = {}

    for atom in atom_types:

        markers[atom] = ax.scatter(
            [], [],
            marker="+",
            s=100,
            label=atom
        )

    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()

    def update():

        num_coords = len(posit_pix)

        for i, atom in enumerate(atom_types):

            if num_coords > i:
                positions = np.asarray(posit_pix[i]).reshape(-1,2)
                markers[atom_types[i]].set_offsets(positions)
            else:
                markers[atom_types[i]].set_offsets(np.empty((0, 2)))
            
        fig.canvas.draw_idle()

    def onclick(event):

        if event.inaxes != ax or event.button != 1:
            return

        if len(posit_pix) >= len(atom_types):
            return

        x = float(event.xdata)
        y = float(event.ydata)

        posit_pix.append([x, y])
        if len(posit_pix) < len(atom_types):
            atom_indicator.value = atom_types[len(posit_pix)]
        else:
            atom_indicator.value = "All atoms selected"

        update()

    def undo(button):

        if len(posit_pix) > 0:

            posit_pix.pop()
            atom_indicator.value = atom_types[len(posit_pix)]

            update()

    fig.canvas.mpl_connect("button_press_event", onclick)
    undo_button.on_click(undo)

    display(widgets.HBox([atom_indicator, undo_button]))

    plt.show()

    if cache_dir is not None:

        save_button = widgets.Button(
            description="Save",
            button_style="success",
            icon="save"
        )

        save_output = widgets.Output()

        def save(button):
            
            np.save(f"{cache_dir}/atom_name_list", atom_types)
            np.save(f"{cache_dir}/posit_pix", np.array(posit_pix))
    
            with save_output:
                save_output.clear_output()
                print(f"Saved: {cache_dir}/atom_name_list")
                print(f"Saved: {cache_dir}/posit_pix")

        save_button.on_click(save)
        display(save_button, save_output)

def unit_cell_peak_finder(
    peak_finder_pad_size_list,
    atom_name_list,
    posit_pix,
    unit_cell_image,
):

    posit_pix_peaks = []
    boundary_peaks = []

    height, width = unit_cell_image.shape

    for i, atom in enumerate(atom_name_list):

        initial_posit = np.asarray(posit_pix[i], dtype=float)

        cen_x = int(np.round(initial_posit[0]))
        cen_y = int(np.round(initial_posit[1]))

        r = peak_finder_pad_size_list[i]

        # Restrict search range to image boundaries
        x_min = max(0, cen_x - r)
        x_max = min(width, cen_x + r + 1)

        y_min = max(0, cen_y - r)
        y_max = min(height, cen_y + r + 1)

        pad = unit_cell_image[y_min:y_max, x_min:x_max]

        # Handle empty pad
        if pad.size == 0:
            posit_pix_peaks.append(initial_posit)

            continue

        # Find maximum intensity
        peak_y, peak_x = np.unravel_index(
            np.argmax(pad), pad.shape
        )

        # Convert to unit cell coordinates
        peak = np.array([
            peak_x + x_min,
            peak_y + y_min
        ], dtype=float)

        on_boundary = (
            peak_x == 0 or
            peak_x == pad.shape[1] - 1 or
            peak_y == 0 or
            peak_y == pad.shape[0] - 1
        )

        if on_boundary:

            posit_pix_peaks.append(initial_posit)
            boundary_peaks.append(atom)

        else:

            posit_pix_peaks.append(peak)

    return np.array(posit_pix_peaks), boundary_peaks

def interactive_peak_finder_unitcell(posit_pix, unit_cell_image, atom_name_list, unitcell_results_dir):

    posit_pix_peaks = None

    # Generate input fields for each atom
    pad_size_widgets = [
        widgets.BoundedIntText(
                                value=3,
                                min=0,
                                max=20,
                                description=str(atom),
                                layout=widgets.Layout(width="180px")
                                )
        for atom in atom_name_list
    ]
    
    # Marker size input
    marker_size_widget = widgets.IntText(
        value=20,
        description="Marker size:"
    )

    # Buttons
    find_button = widgets.Button(
        description="Find peak",
        button_style="primary",
        icon="search"
    )
    
    save_button = widgets.Button(
        description="Save",
        button_style="success",
        icon="save",
        disabled=True
    )
    
    output = widgets.Output()
    save_output = widgets.Output()

    def find_peak(button):
    
        nonlocal posit_pix_peaks
    
        save_button.disabled = True
    
        peak_finder_pad_size_list = [
            w.value for w in pad_size_widgets
        ]
    
        marker_size = marker_size_widget.value
    
        with output:
    
            output.clear_output(wait=True)
            plt.close("all")
    
            posit_pix_peaks, boundary_peaks =unit_cell_peak_finder(
                peak_finder_pad_size_list,
                atom_name_list,
                posit_pix,
                unit_cell_image,
            )

            for atom in boundary_peaks:
                print(
                    f"{atom}: Maximum found on pad boundaries "
                    f"Original position retained."
                )
                
            plt.figure()
            plt.imshow(unit_cell_image, cmap = "grey", vmin=0, vmax=10)
            for i, atom in enumerate(atom_name_list):
                plt.scatter([posit_pix_peaks[i][0]], [posit_pix_peaks[i][1]], s = marker_size, label=atom)

            plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
            plt.tight_layout()
            
            plt.show()
            
            save_button.disabled = False

    def save_peaks(button):
    
        np.save(
            f"{unitcell_results_dir}/posit_pix_peaks",
            np.array(posit_pix_peaks)
        )
    
        with save_output:
            save_output.clear_output()
            print(f"Saved: {unitcell_results_dir}/posit_pix_peaks")

    find_button.on_click(find_peak)
    save_button.on_click(save_peaks)

    # Arrange input fields
    pad_size_layout = widgets.GridBox(
        children=pad_size_widgets,
        layout=widgets.Layout(
            grid_template_columns="repeat(3, 180px)",
            grid_gap="5px 10px"
        )
    )
    
    display(
        widgets.VBox([
            widgets.HTML("<b>Peak finder pad sizes</b>"),
            pad_size_layout,
            marker_size_widget,
            widgets.HBox([find_button, save_button]),
            output,
            save_output
        ])
    )

        
def unpack_atom_type(packed_array, lattice_num, atom_name_list):

    unpacked_array = {}
    
    accul = 0

    for atom in atom_name_list:

        unpacked_array[atom] = packed_array[:, accul : accul + lattice_num]
        accul += lattice_num

    return unpacked_array

def unit_cell_optimization_result(posit_pix, pad_size, unit_cell_image, unit_cell_image_shape, unitcell_results_dir, atom_name_list, marker_size):

    dposit = np.load(f"{unitcell_results_dir}/atom_positions_in_unit_cell.npy")
    unit_cell_params =  np.load(f"{unitcell_results_dir}/unit_cell_params.npy")
    
    tfv_dposit = tf.Variable(tf.cast(dposit, dtype = tf.float32))
    tfv_unit_cell_params = tf.Variable(tf.cast(unit_cell_params, dtype = tf.float32))
    
    positions = posit_pix.T

    X_pad, Y_pad, pad_indices = prepare_geometry(positions, pad_size, im_shape=unit_cell_image_shape, periodic=True)

    tf_X_pad = tf.convert_to_tensor(X_pad, dtype = tf.float32)
    tf_Y_pad = tf.convert_to_tensor(Y_pad, dtype = tf.float32)
    tf_pad_indicies = tf.convert_to_tensor(pad_indices, dtype=tf.int32)
    
    atom_resolved_positions = unpack_atom_type(positions+dposit, 1, atom_name_list)
    atom_resolved_params = unpack_atom_type(unit_cell_params, 1, atom_name_list)

    Unit_cell_markers = plt.figure()
        
    plt.imshow(unit_cell_image, cmap = "gray", vmin=0, vmax=10)
    plt.title("Unit cell w/ markers")

    unit_cell_information = ""
    
    for atom in atom_name_list:
    
        plt.scatter(
            atom_resolved_positions[atom][0, :],
            atom_resolved_positions[atom][1, :],
            s=marker_size,
            label=atom
        )
    
        positions = atom_resolved_positions[atom].T
        params = atom_resolved_params[atom].T
    
        columns = ["x", "y", "A", "eta", "sig_iso", "sig_x", "sig_y", "theta"]
    
        # Table title
        table_string = f"Atomic positions and Gaussian parameters of {atom}:\n\n"
    
        # Column headers
        table_string += "".join(f"{name:>10}" for name in columns) + "\n"
        table_string += "-" * (10 * len(columns)) + "\n"
    
        # Table rows
        for position, param in zip(positions, params):
    
            values = [*position, *param]
    
            table_string += "".join(f"{v:>10.2f}" for v in values) + "\n"
    
        table_string += "\n"
    
        print(table_string)
    
        unit_cell_information += table_string

    plt.legend(loc = "lower left",
              bbox_to_anchor = (1.02, 0),
              frameon=False)
    
    Unit_cell_comparison, ax = plt.subplots(1, 2, figsize = (10, 5))

    simul_image = gf.Gaussian_unitcell(tf_X_pad, tf_Y_pad, tf_pad_indicies, tfv_dposit, tfv_unit_cell_params, unit_cell_image_shape)
    
    ax[0].imshow(unit_cell_image, cmap = "gray", vmin=0, vmax=10)
    ax[0].set_title("Unit cell")
    ax[1].imshow(simul_image, cmap = "gray", vmin=0, vmax=10)
    ax[1].set_title("Simulated unit cell")

    with open(f"{unitcell_results_dir}/unit_cell_information.txt", "w") as file:
        file.write(unit_cell_information)

    return (tfv_dposit, tfv_unit_cell_params, atom_resolved_positions, atom_resolved_params, simul_image, Unit_cell_markers, Unit_cell_comparison)

def prepare_geometry(positions, pad_size):

    positions = np.asarray(positions)
    pad_size = int(pad_size)

    r = np.arange(-pad_size, pad_size + 1)

    X, Y = np.meshgrid(r, r)

    X = X.reshape(1, -1)
    Y = Y.reshape(1, -1)

    pixel_x = positions[0, :, None] + pad_size + X
    pixel_y = positions[1, :, None] + pad_size + Y

    indices = np.stack([pixel_y, pixel_x], axis=-1)
    indices = indices.reshape(-1, 2)

    return X, Y, indices

def positions_params_gen(lattices, posit_pix, tfv_dposit, tfv_unit_cell_params, lattice_num):

    atom_type_num = len(posit_pix)
    lattices = lattices.reshape(-1, 2).T

    positions = []
    params = []
          
    for i in range(atom_type_num):
        positions_atom = lattices + np.asarray(posit_pix[i])[:, None] + np.asarray(tfv_dposit[:, i])[:, None]
        params_atom = np.asarray(tfv_unit_cell_params[:,i]).reshape(-1, 1)
        params_atom = np.tile(params_atom, (1, lattice_num))
        
        positions.append(positions_atom)
        params.append(params_atom)

    positions = np.concatenate(positions, axis = 1)
    params = np.concatenate(params, axis = 1)
        
    return positions, params

def positions_peak_finder(
    positions_c,
    atom_name_list,
    lattice_num,
    peak_finder_pad_size_list,
    im_analyzed,
):

    positions_peak = np.asarray(positions_c, dtype=float).copy()
    height, width = im_analyzed.shape

    accul = 0

    on_boundaries = {}
    boundary_positions = []

    for i, atom in enumerate(atom_name_list):

        r = peak_finder_pad_size_list[i]

        for _ in range(lattice_num):

            initial_posit = positions_c[:, accul]

            cen_x = int(np.round(initial_posit[0]))
            cen_y = int(np.round(initial_posit[1]))

            # Restrict search range to image boundaries
            x_min = max(0, cen_x - r)
            x_max = min(width, cen_x + r + 1)

            y_min = max(0, cen_y - r)
            y_max = min(height, cen_y + r + 1)

            pad = im_analyzed[y_min:y_max, x_min:x_max]

            # Handle empty pad
            if pad.size == 0:

                accul += 1
                continue

            # Find maximum intensity
            peak_y, peak_x = np.unravel_index(
                np.argmax(pad), pad.shape
            )

            # Convert to original image coordinates
            peak = np.array([
                peak_x + x_min,
                peak_y + y_min
            ], dtype=float)

            on_boundary = (
                peak_x == 0 or
                peak_x == pad.shape[1] - 1 or
                peak_y == 0 or
                peak_y == pad.shape[0] - 1
                )

            if on_boundary:

                on_boundaries[atom] = (
                    on_boundaries.get(atom, 0) + 1
                )

                boundary_positions.append([
                    accul,
                    initial_posit[0],
                    initial_posit[1]
                    ])

            else:

                positions_peak[:, accul] = peak

            accul += 1

    boundary_positions = np.asarray(boundary_positions).reshape(-1, 3)
    
    return positions_peak, on_boundaries, boundary_positions

def interactive_peak_finder(
    positions,
    lattice_num,
    im_analyzed,
    atom_name_list,
    cache_dir
):

    positions_peak = None
    boundary_positions = None
    
    im_original = np.asarray(im_analyzed, dtype=float).copy()
    im_smoothed = im_original.copy()

    fig = None
    ax = None
    image_plot = None

    # Generate input fields for each atom
    pad_size_widgets = [
        widgets.BoundedIntText(
            value=3,
            min=0,
            max=20,
            description=str(atom),
            layout=widgets.Layout(width="180px")
        )
        for atom in atom_name_list
    ]

    # Marker size input
    marker_size_widget = widgets.BoundedIntText(
        value=10,
        min=1,
        max=1000,
        description="Marker size:"
    )

    # Gaussian smoothing slider
    sigma_widget = widgets.FloatSlider(
        value=0.0,
        min=0.0,
        max=5.0,
        step=0.1,
        description="Sigma:",
        continuous_update=True,
        readout_format=".1f",
        layout=widgets.Layout(
            width="90%",
            display="none"
        )
    )

    # Buttons
    find_button = widgets.Button(
        description="Find peak",
        button_style="primary",
        icon="search"
    )

    save_button = widgets.Button(
        description="Save",
        button_style="success",
        icon="save",
        disabled=True
    )

    output = widgets.Output()
    save_output = widgets.Output()

    # Update Gaussian smoothing
    def update_sigma(change):

        nonlocal im_smoothed

        sigma = sigma_widget.value

        if sigma == 0:
            im_smoothed = im_original.copy()
        else:
            im_smoothed = gaussian_filter(
                im_original,
                sigma=sigma
            )

        # Disable saving until peak detection is repeated
        save_button.disabled = True

        # Update the displayed image
        if image_plot is not None:

            image_plot.set_data(im_smoothed)

            ax.set_title(
                f"Gaussian sigma = {sigma:.1f} "
                "(Peak detection required)"
            )

            fig.canvas.draw_idle()

    # Peak detection
    def find_peak(button):

        nonlocal positions_peak, boundary_positions
        nonlocal fig, ax, image_plot

        save_button.disabled = True

        # Make the Gaussian slider visible
        sigma_widget.layout.display = "flex"

        peak_finder_pad_size_list = [
            w.value for w in pad_size_widgets
        ]

        marker_size = marker_size_widget.value

        with output:

            output.clear_output(wait=True)

            if fig is not None:
                plt.close(fig)

            positions_peak, on_boundaries, boundary_positions = (
                positions_peak_finder(
                    positions,
                    atom_name_list,
                    lattice_num,
                    peak_finder_pad_size_list,
                    im_smoothed
                )
            )

            # Report rejected positions
            for atom in on_boundaries:

                n = on_boundaries[atom]

                print(
                    f"{atom}: {n}/{lattice_num} maxima "
                    f"found on pad boundaries. "
                    f"Original positions retained."
                )

            # Unpack atomic positions
            atom_resolved_positions_peak = unpack_atom_type(
                positions_peak,
                lattice_num,
                atom_name_list
            )

            # Plot atomic positions
            fig, ax = plt.subplots()

            image_plot = ax.imshow(
                im_smoothed,
                cmap="gray",
                vmin=0,
                vmax=10
            )

            ax.set_title(
                f"Detected atomic positions "
                f"(Sigma = {sigma_widget.value:.1f})"
            )

            for atom in atom_name_list:

                ax.scatter(
                    atom_resolved_positions_peak[atom][0, :],
                    atom_resolved_positions_peak[atom][1, :],
                    s=marker_size,
                    label=atom
                )

            ax.legend(
                loc="upper left",
                bbox_to_anchor=(1.02, 1)
            )

            fig.tight_layout()
            plt.show()

            save_button.disabled = False

    # Save atomic positions and smoothed image
    @save_output.capture(clear_output=True, wait=True)
    def save_peaks(button):

        np.save(
            f"{cache_dir}/positions_peak",
            positions_peak
        )

        np.save(
            f"{cache_dir}/im_clipped",
            im_smoothed
        )

        np.save(
            f"{cache_dir}/on_boundaries",
            boundary_positions
        )

        print(f"Saved: {cache_dir}/positions_peak.npy")
        print(f"Saved: {cache_dir}/im_clipped.npy")
        print(f"Saved: {cache_dir}/on_boundaries.npy")

    # Connect widgets
    sigma_widget.observe(update_sigma, names="value")

    find_button.on_click(find_peak)
    save_button.on_click(save_peaks)

    # Arrange input fields
    pad_size_layout = widgets.GridBox(
        children=pad_size_widgets,
        layout=widgets.Layout(
            grid_template_columns="repeat(3, 180px)",
            grid_gap="5px 10px"
        )
    )

    display(
        widgets.VBox([
            widgets.HTML("<b>Peak finder pad sizes</b>"),
            pad_size_layout,
            marker_size_widget,
            widgets.HBox([find_button, save_button]),
            sigma_widget,
            output,
            save_output
        ])
    )

def manual_corrections(positions_peak, on_boundaries, im_clipped, pad_size, cache_dir):

    n = on_boundaries.shape[0]
    height, width = im_clipped.shape

    if n == 0:
        print("No rejected atomic positions.")
        return

    index_current = 0

    # [x, y, updated]
    coordinates_updated = np.zeros((n, 3), dtype=float)
    coordinates_updated[:, :2] = on_boundaries[:, 1:3]

    x, y = coordinates_updated[index_current, :2]

    # Widgets
    prev_button = widgets.Button(
        description="Previous",
        icon="arrow-left",
        button_style="primary"
    )

    next_button = widgets.Button(
        description="Next",
        icon="arrow-right",
        button_style="primary"
    )

    update_button = widgets.Button(
        description="Update positions",
        button_style="primary",
        icon="refresh"
    )

    save_button = widgets.Button(
        description="Save",
        button_style="success",
        icon="save"
    )

    save_output = widgets.Output()

    # Generate cropped image
    def get_image():

        _, x_c, y_c = on_boundaries[index_current]

        x_c = int(np.round(x_c))
        y_c = int(np.round(y_c))

        x_min = max(x_c - pad_size, 0)
        x_max = min(x_c + pad_size + 1, width)

        y_min = max(y_c - pad_size, 0)
        y_max = min(y_c + pad_size + 1, height)

        im_current = im_clipped[y_min:y_max, x_min:x_max]

        extent = [
            x_min - 0.5,
            x_max - 0.5,
            y_max - 0.5,
            y_min - 0.5
        ]

        return im_current, extent

    # Initialize figure
    im_current, extent = get_image()

    with plt.ioff():

        fig, ax = plt.subplots(1, 1)

        image_plot = ax.imshow(
            im_current,
            cmap="gray",
            vmin=0,
            vmax=10,
            extent=extent,
            origin="upper"
        )

        marker_coords = ax.scatter(
            [x], [y],
            marker="+",
            color="blue",
            s=100
        )

        ax.set_title(f"1/{n}")

    # Update displayed image and marker
    def update_display():

        nonlocal x, y

        im_current, extent = get_image()

        # Update image
        image_plot.set_data(im_current)
        image_plot.set_extent(extent)

        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])

        # Retrieve stored position
        x, y, upd = coordinates_updated[index_current]

        # Update marker
        color = "red" if upd else "blue"

        marker_coords.set_offsets([[x, y]])
        marker_coords.set_color(color)

        # Update title
        num_updated = np.count_nonzero(
            coordinates_updated[:, 2]
        )

        ax.set_title(
            f"{index_current + 1}/{n} "
            f"(Corrected: {num_updated}/{n})"
        )

        # Update button states
        prev_button.disabled = (index_current == 0)
        next_button.disabled = (index_current == n - 1)

        fig.canvas.draw_idle()

    # Select a new position by mouse click
    def onclick(event):

        nonlocal x, y

        if event.inaxes != ax or event.button != 1:
            return

        if event.xdata is None or event.ydata is None:
            return

        x_new = int(np.round(event.xdata))
        y_new = int(np.round(event.ydata))

        if not (0 <= x_new < width and 0 <= y_new < height):
            return

        x, y = x_new, y_new

        marker_coords.set_offsets([[x, y]])
        marker_coords.set_color("blue")

        fig.canvas.draw_idle()

    # Navigate to next position
    def update_next(button):

        nonlocal index_current

        if index_current >= n - 1:
            return

        index_current += 1

        update_display()

    # Navigate to previous position
    def update_prev(button):

        nonlocal index_current

        if index_current == 0:
            return

        index_current -= 1

        update_display()

    # Confirm corrected position
    def update_positions(button):

        index = int(on_boundaries[index_current, 0])

        positions_peak[:, index] = [x, y]

        coordinates_updated[index_current] = [
            x, y, 1
        ]

        update_display()

    # Save corrected positions
    @save_output.capture(clear_output=True, wait=True)
    def save_peaks(button):

        np.save(
            f"{cache_dir}/positions_peak",
            positions_peak
        )

        num_updated = np.count_nonzero(
            coordinates_updated[:, 2]
        )

        print(f"Saved: {cache_dir}/positions_peak.npy")
        print(f"Corrected positions: {num_updated}/{n}")

    # Connect events
    fig.canvas.mpl_connect("button_press_event", onclick)

    next_button.on_click(update_next)
    prev_button.on_click(update_prev)
    update_button.on_click(update_positions)
    save_button.on_click(save_peaks)

    # Display widgets
    display(
        widgets.VBox([
            widgets.HBox([
                prev_button,
                next_button,
                update_button,
                save_button
            ]),
            fig.canvas,
            save_output
        ])
    )

    update_display()

def prepare_geometry(positions, pad_size, im_shape=None, periodic=False):

    positions = np.asarray(positions, dtype=np.int32)
    pad_size = int(pad_size)

    r = np.arange(-pad_size, pad_size + 1, dtype=np.int32)

    X, Y = np.meshgrid(r, r)

    X = X.reshape(1, -1)
    Y = Y.reshape(1, -1)

    if periodic:

        pixel_x = (positions[0, :, None] + X) % im_shape[1]
        pixel_y = (positions[1, :, None] + Y) % im_shape[0]

    else:

        pixel_x = positions[0, :, None] + pad_size + X
        pixel_y = positions[1, :, None] + pad_size + Y

    indices = np.stack([pixel_y, pixel_x], axis=-1)
    indices = indices.reshape(-1, 2)

    return X, Y, indices.astype(np.int32)
    
def free_atom_opmization_results(positions, lattice_num, atom_name_list, pad_size, im_analyzed, marker_size, results_dir):

    im_shape = im_analyzed.shape
    
    params = np.load(f"{results_dir}/params.npy")
    dpositions = np.load(f"{results_dir}/dpositions.npy")

    X_pad, Y_pad, pad_indices = prepare_geometry(positions, pad_size)
    
    tfv_params = tf.Variable(params, dtype = tf.float32)
    tfv_dpositions = tf.Variable(dpositions, dtype = tf.float32)
    
    atom_resolved_positions = unpack_atom_type(positions+dpositions, lattice_num, atom_name_list)
    atom_resolved_params = unpack_atom_type(params, lattice_num, atom_name_list)
    
    plt.imshow(im_analyzed, cmap = "gray", vmin = 0, vmax = 10)
    plt.title("TEM image with markers")
    
    for atom in atom_name_list:
        
        plt.scatter(atom_resolved_positions[atom][0,:], atom_resolved_positions[atom][1,:], s = marker_size, label = atom)

    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    plt.show()
    
    fig, ax = plt.subplots(1, 2, figsize = (10, 5))
    
    ax[0].imshow(im_analyzed, cmap = "gray", vmin = 0, vmax = 10)
    ax[0].set_title("TEM image")
    
    ax[1].imshow(gf.Gaussian_np_fine(X_pad, Y_pad, pad_indices, dpositions, params, pad_size, im_shape), cmap = "gray", vmin = 0, vmax = 10)
    ax[1].set_title("Simulated TEM image")

    return tfv_params, tfv_dpositions, atom_resolved_positions, atom_resolved_params


def boundary_cut(atom_resolved_positions, atom_resolved_params,
                 row, col, cut_row, cut_col, row_cut_start, col_cut_start):

    atom_resolved_positions_cut = {}
    atom_resolved_params_cut = {}

    for atom in atom_resolved_positions:

        pos = atom_resolved_positions[atom].copy()
        par = atom_resolved_params[atom].copy()

        pos[0] = pos[0] - col_cut_start
        pos[1] = pos[1] - row_cut_start

        pos = pos.reshape(pos.shape[0], row, col)
        par = par.reshape(par.shape[0], row, col)

        pos = pos[:, cut_row:row-cut_row, cut_col:col-cut_col]
        par = par[:, cut_row:row-cut_row, cut_col:col-cut_col]

        atom_resolved_positions_cut[atom] = pos.reshape(pos.shape[0], -1)
        atom_resolved_params_cut[atom] = par.reshape(par.shape[0], -1)

    return atom_resolved_positions_cut, atom_resolved_params_cut


# -*- coding: utf-8 -*-
"""
Created on Tue Oct 29 21:55:00 2024

@author: Admin
"""

import numpy as np
import tensorflow as tf
from math import pi

@tf.recompute_grad
def Gaussian_values(X, Y, dpositions, params):

    dx = X - dpositions[0, :, None]
    dy = Y - dpositions[1, :, None]

    A   = params[0, :, None]
    eta = params[1, :, None]
    sig_iso = params[2, :, None]
    sig_x   = params[3, :, None]
    sig_y   = params[4, :, None]
    theta   = params[5, :, None] * np.pi / 180
     
    cos_theta = tf.cos(theta)
    sin_theta = tf.sin(theta)

    dxp = dx*cos_theta + dy*sin_theta
    dyp = -dx*sin_theta + dy*cos_theta

    iso =  tf.exp(-(dx**2 + dy**2)/(2*sig_iso**2))
    aiso = tf.exp(-(dxp**2/(2*sig_x**2))-(dyp**2/(2*sig_y**2)))

    return A*((1-eta)*iso + eta*aiso)

def Gaussian_fine(X, Y, indices, tfv_dposition, tfv_params, pad_size, im_shape, batch_size=500):

    atom_num = tfv_params.shape[1]
    pixel_num = X.shape[1]

    board_shape = (
        im_shape[0] + 2*pad_size,
        im_shape[1] + 2*pad_size
    )

    image = tf.zeros(board_shape, dtype=tf.float32)

    for start in range(0, atom_num, batch_size):

        end = min(start + batch_size, atom_num)

        dposition_batch = tfv_dposition[:, start:end]
        params_batch = tfv_params[:, start:end]

        indices_batch = indices[
            start*pixel_num:end*pixel_num
        ]

        values = Gaussian_values(
            X, Y, dposition_batch, params_batch
        )

        image = tf.tensor_scatter_nd_add(
            image,
            indices_batch,
            tf.reshape(values, [-1])
        )

    return image[
        pad_size:pad_size + im_shape[0],
        pad_size:pad_size + im_shape[1]
    ]

def Gaussian_np_fine(X, Y, indices, dpositions, params,
                     pad_size, im_shape, batch_size=500):

    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    indices = np.asarray(indices, dtype=np.int32)

    dpositions = np.asarray(dpositions, dtype=np.float32)
    params = np.asarray(params, dtype=np.float32)

    pad_size = int(pad_size)

    atom_num = params.shape[1]
    pixel_num = X.shape[1]

    height = im_shape[0] + 2*pad_size
    width  = im_shape[1] + 2*pad_size

    image = np.zeros((height, width), dtype=np.float32)

    deg_to_rad = np.float32(np.pi / 180)
    two = np.float32(2.0)

    for start in range(0, atom_num, batch_size):

        end = min(start + batch_size, atom_num)

        params_batch = params[:, start:end]
        dpositions_batch = dpositions[:, start:end]

        indices_batch = indices[
            start*pixel_num:end*pixel_num
        ]

        dx = X - dpositions_batch[0, :, None]
        dy = Y - dpositions_batch[1, :, None]

        A        = params_batch[0, :, None]
        eta   = params_batch[1, :, None]
        sig_iso   = params_batch[2, :, None]
        sig_x   = params_batch[3, :, None]
        sig_y   = params_batch[4, :, None]
        theta    = params_batch[5, :, None] * deg_to_rad

        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)

        dxp = dx*cos_theta + dy*sin_theta
        dyp = -dx*sin_theta + dy*cos_theta

        iso = np.exp(-(dx**two + dy**two)/(two*sig_iso**two))
        aiso = np.exp(-(dxp**two/(two*sig_x**2))-(dyp**two/(two*sig_y**2)))

        values = A*((1 - eta)*iso + eta*aiso)

        np.add.at(image,
            (indices_batch[:, 0], indices_batch[:, 1]),
            values.ravel()
        )

    return image[
        pad_size:pad_size + im_shape[0],
        pad_size:pad_size + im_shape[1]
    ]

def Gaussian_unitcell(X, Y, indices, tfv_dposit, tfv_unit_cell_params,  figsize):

    values = Gaussian_values(X, Y, tfv_dposit, tfv_unit_cell_params)

    image = tf.scatter_nd(indices, tf.reshape(values, [-1]), [figsize[0], figsize[1]])

    return image

def Gaussian_constraints(params):

    return tf.concat([
        tf.maximum(params[0:1], 0.1),
        tf.clip_by_value(params[1:2], 0.0, 1.0),
        tf.maximum(params[2:5], 1.0),
        params[5:6]
    ], axis=0)
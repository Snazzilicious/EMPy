""" This module contains functions and classes to support the
Physical Optics Shooting and Bouncing Rays.
"""

import os
import sys

import numpy as np
import ctypes


this_dir = os.path.sep.join( os.path.abspath(__file__).split(os.path.sep)[:-1] )
nanort_lib = None
try:
    nanort_lib = ctypes.CDLL( this_dir + os.path.sep + "RayTracing/libnanortlib.so" )
    
    nanort_lib.get_handle.argtypes = [ctypes.c_ulong, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint)]
    nanort_lib.get_handle.restype = ctypes.c_void_p
    
    nanort_lib.intersects_first_interface.argtypes = [
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_long),
        ctypes.c_void_p
    ]
    nanort_lib.intersects_first_interface.restype = None
    
    nanort_lib.free_handle.argtypes = [ctypes.c_void_p]
    nanort_lib.free_handle.restype = None
except OSError:
    print("Could not import nanortlib, using Trimesh")



class RayTracerNanoRT:
    """Ray‑tracer backed by the native *nanort* library.

    This implementation creates a C‑level handle to the geometry using
    ``nanort_lib.get_handle`` and calls ``nanort_lib.intersects_first_interface``
    for batch ray‑intersection queries. It is significantly faster than the
    pure‑Python fallback when the compiled library is available.
    """
    def __init__( self, vertices, faces ):
        """Create a nanort handle for the supplied mesh.

        Parameters
        ----------
        vertices : np.ndarray
            Array of shape *(N, 3)* containing vertex coordinates.
        faces : np.ndarray
            Integer array of shape *(M, 3)* specifying triangle indices.
        """
        
        n_faces = len(faces)
        vertices_ptr = vertices.ctypes.data_as( ctypes.POINTER(ctypes.c_double) )
        self.faces = faces.astype( ctypes.c_uint )
        faces_ptr = self.faces.ctypes.data_as( ctypes.POINTER(ctypes.c_uint) )
        
        self.nanort_handle = nanort_lib.get_handle( n_faces, vertices_ptr, faces_ptr )
    
    def intersects_first( self, ray_orgs, ray_dirs ):
        """Return the index of the first intersected triangle for each ray.

        Parameters
        ----------
        ray_orgs : np.ndarray
            Origins of the rays, shape *(R, 3)*.
        ray_dirs : np.ndarray
            Directions of the rays, shape *(R, 3)*.

        Returns
        -------
        np.ndarray
            Integer array of length *R* where each entry is the triangle
            index (or ``-1`` if no intersection occurred).
        """
        
        n_rays = len(ray_orgs)
        hit_indices = -np.ones( n_rays, dtype=np.int64 ) # consistent with c_long according to np.ctypeslib.as_ctypes_type(np.int64)
        
        orgs_ptr = ray_orgs.ctypes.data_as( ctypes.POINTER(ctypes.c_double) )
        dirs_ptr = ray_dirs.ctypes.data_as( ctypes.POINTER(ctypes.c_double) )
        hits_ptr = hit_indices.ctypes.data_as( ctypes.POINTER(ctypes.c_long) )
        
        nanort_lib.intersects_first_interface( n_rays, orgs_ptr, dirs_ptr, hits_ptr, self.nanort_handle )
        
        return hit_indices
    
    
    def __del__(self):
        """Release the native nanort handle when the tracer is garbage‑collected."""
        nanort_lib.free_handle( self.nanort_handle )


import trimesh

class RayTracerTrimesh:
    """Fallback ray‑tracer that uses the pure‑Python *trimesh* library.

    It provides the same ``intersects_first`` API as ``RayTracerNanoRT``
    but is slower because the intersection logic runs in Python/NumPy.
    """
    def __init__( self, vertices, faces ):
        """Construct a ``trimesh.Trimesh`` object from vertex and face arrays.

        Parameters
        ----------
        vertices : np.ndarray
            Array of shape *(N, 3)* containing vertex coordinates.
        faces : np.ndarray
            Integer array of shape *(M, 3)* specifying triangle indices.
        """
        self.trimesh_handle = trimesh.Trimesh( vertices=vertices, faces=faces )
    
    def intersects_first( self, ray_orgs, ray_dirs ):
        """Return the index of the first intersected triangle for each ray.

        Parameters
        ----------
        ray_orgs : np.ndarray
            Origins of the rays, shape *(R, 3)*.
        ray_dirs : np.ndarray
            Directions of the rays, shape *(R, 3)*.

        Returns
        -------
        np.ndarray
            Integer array of length *R* where each entry is the triangle
            index (or ``-1`` if no intersection occurred).
        """
        return self.trimesh_handle.ray.intersects_first( ray_origins=ray_orgs, ray_directions=ray_dirs )



if nanort_lib is not None:
    RayTracer = RayTracerNanoRT
else:
    RayTracer = RayTracerTrimesh



"""Asymptotic current formulas
"""

from .EM_Utils import H_from_E

def PO_current_from_H( H_pol, normals ):
    """Calculate the asymptotic surface current from a magnetic field.

    The formula used is ``J = 2 * (n × H)`` where ``n`` are the surface
    normals and ``H`` is the magnetic field vector.
    """
    return 2 * np.cross( normals, H_pol )

def PO_current_from_E( prop_dir, E_pol, normals ):
    """Compute surface current from an electric field.

    The electric field ``E`` is first converted to a magnetic field using
    :func:`EM_Utils.H_from_E`, then the current is obtained via
    ``PO_current_from_H``.
    """
    H_pol = H_from_E( prop_dir, E_pol )
    return PO_current_from_H( H_pol, normals )




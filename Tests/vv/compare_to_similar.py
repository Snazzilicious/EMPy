

import numpy as np
import h5py
import os
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import sys

from vv_util import get_case_string

empy_dir = os.path.sep.join( os.path.abspath(__file__).split(os.path.sep)[:-4] )
sys.path.insert( 0, empy_dir )

import EMPy as ep


def compare_similar_methods( method1, method2 ):

	pdf = PdfPages(f"{method1}-{method2}_comparison.pdf")

	for mesh in ["Cylinder", "Plate", "Dihedral", "tooth", "Sphere"]:
		for freq in ["200M","400M"]:
			
			filename1 = os.path.join( "test_data", get_case_string( method1, mesh, freq ) ) + ".h5"
			res1 = h5py.File(filename1,"r")
			
			filename2 = os.path.join( "test_data", get_case_string( method2, mesh, freq ) ) + ".h5"
			res2 = h5py.File(filename2,"r")
			
			for exc_label in res1["bistatic_sweep"]:

				eval_angles = res1["bistatic_sweep"][exc_label]["angles"][:,:]
				sweep_length = len(eval_angles)//3

				for i_pol,s_pol in enumerate(["XX", "XZ", "ZX", "ZZ"]):

					fld1 = res1["bistatic_sweep"][exc_label]["farfield"][:,i_pol]
					fld2 = res2["bistatic_sweep"][exc_label]["farfield"][:,i_pol]
					
					plt.figure()
					for i in range(3):
						beg = i*sweep_length
						end = (i+1)*sweep_length
						
						fixed_obs_angle = np.rad2deg( eval_angles[beg,3] )

						plt.plot( eval_angles[beg:end,2], ep.EM.to_dBsm(fld1[beg:end]), label=f"{method1} z={fixed_obs_angle:.0f}" )
						plt.plot( eval_angles[beg:end,2], ep.EM.to_dBsm(fld2[beg:end]), label=f"{method2} z={fixed_obs_angle:.0f}" )
						
					pltname = f"{mesh}-{freq}-{exc_label}-{s_pol}"
					plt.title(pltname)
					plt.xlabel("\\phi (radians)")
					plt.ylabel("dBsm")
					plt.legend()
						
					pdf.savefig()
					plt.close()

	pdf.close()


compare_similar_methods( "mfie", "ipo" )
compare_similar_methods( "posbr", "ipo" )




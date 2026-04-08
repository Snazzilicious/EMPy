
import numpy as np
import h5py
import os
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import EMPy as ep


def compare_to_data( method, meshes, frequencies, DataPresenter, pol_map={} ):

	pdf = PdfPages(f"{method}-{DataPresenter.type_string}_comparison.pdf")

	for mesh in meshes:
		for freq in frequencies:
			
			method_filename = os.path.join( "test_data", get_case_string( "mfie", mesh, freq ) )
			method_res = h5py.File(method_filename,"r")
			
			data_pres = DataPresenter( mesh, freq )
			
			for exc_label in method_res["bistatic"]:

				eval_angles = method_res["bistatic"][exc_label]["angles"][:,:]
				sweep_length = len(eval_angles)//3

				for i_pol,s_pol in enumerate(["XX", "XZ", "ZX", "ZZ"]):
					mapped_pol = pol_map.get( s_pol, s_pol )

					method_fld = method_res["bistatic"][exc_label]["farfield"][:,i_pol]
					
					data_regressor = data_pres.get_regressor( mapped_pol )
					data_fld = data_regressor( eval_angles )
					
					plt.figure()
					for i in range(3):
						beg = i*sweep_length
						end = (i+1)*sweep_length

						fixed_obs_angle = np.rad2deg( eval_angles[beg,3] )

						plt.plot( eval_angles[beg:end,2], ep.EM.to_dBsm(data_fld[beg:end]), label=f"{DataPresenter.type_string} z={fixed_obs_angle:.0f}" )
						plt.plot( eval_angles[beg:end,2], ep.EM.to_dBsm(method_fld[beg:end]), label=f"{method} z={fixed_obs_angle:.0f}" )
						
					pltname = f"{mesh}-{freq}-{exc_label}-{s_pol}"
					plt.title(pltname)
					plt.xlabel("\\phi (radians)")
					plt.ylabel("dBsm")
					plt.legend()
						
					pdf.savefig()
					plt.close()

	pdf.close()



class StarsDataPresenter :
	type_string = "Stars"
	
	def __init__( self, mesh, frequency ):
		stars_folder = f"/home/iholloway/scratch/vv_empy/stars/{freq}MHz/{mesh}/output"
		stars_filename = [ name for name in os.listdir(stars_folder) if ".fld" in name ][0]
		self.stars_res = ep.Stars.get_stars_fld(os.path.join( stars_folder, stars_filename ))
	
	def get_regressor( self, pol ):
		return ep.Results.FieldRegressor( self.stars_res[pol][0], self.stars_res[pol][1] )


class AuroraDataPresenter :
	type_string = "Aurora"

	def __init__( self, mesh, frequency ):
		aurora_folder = f"/home/iholloway/scratch/vv_empy/stars/{freq}MHz/{mesh}/output"
		aurora_filename = [ name for name in os.listdir(aurora_folder) if ".h5" in name ][0]
		self.aurora_res = ep.Aurora.get_aurora_fld(os.path.join( aurora_folder, aurora_filename ))
	
	def get_regressor( self, pol ):
		return ep.Results.FieldRegressor( self.aurora_res[mapped_pol][0], self.aurora_res[mapped_pol][1] )
		

pol_map = { "XX":"ZZ", "XZ":"ZX", "ZX":"XZ", "ZZ":"XX" }

compare_to_data( "mfie", ["Cylinder", "tooth", "Sphere"], ["200","400"], StarsDataPresenter, pol_map ):
compare_to_data( "posbr", ["Cylinder", "Plate", "Dihedral", "tooth", "Sphere"], ["200","400"], AuroraDataPresenter, pol_map ):








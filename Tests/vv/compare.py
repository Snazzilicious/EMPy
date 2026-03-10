

import EMPy as ep
import h5py
import os
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


# XXX because comparing E to H
pol_map = { "XX":"ZZ", "XZ":"ZX", "ZX":"XZ", "ZZ":"XX" }

pdf = PdfPages("vvreport.pdf")


for case in ["cylinder","sphere","tooth"]:
	for freq in ["200","400"]:
		stars_folder = f"/home/iholloway/scratch/vv_empy/stars/{freq}MHz/{case}/output"
		stars_filename = [ name for name in os.listdir(stars_folder) if ".fld" in name ][0]
		stars_res = ep.Stars.get_stars_fld(os.path.join( stars_folder, stars_filename ))
		
		mfie_filename = f"/home/iholloway/scratch/vv_empy/mfie/mfie_{case}_{freq}.h5"
		mfie_res = h5py.File(mfie_filename,"r")
		
		for i_exc in range(9):

			eval_angles = mfie_res["bistatic"][f"bf{i_exc+1}"]["angles"][:,:]
			sweep_length = len(eval_angles)//3

			for i_pol,s_pol in enumerate(["XX", "XZ", "ZX", "ZZ"]):
				mapped_pol = pol_map[s_pol]

				stars_reg = ep.Results.FieldRegressor( stars_res[mapped_pol][0], stars_res[mapped_pol][1] )
				mfie_reg = ep.Results.FieldRegressor( eval_angles, mfie_res["bistatic"][f"bf{i_exc+1}"]["farfield"][:,i_pol] )

				for i in range(3):
					beg = i*sweep_length
					end = (i+1)*sweep_length
					
					plt.figure()

					stars_fld = stars_reg( eval_angles[beg:end] )
					mfie_fld = mfie_reg( eval_angles[beg:end] )

					plt.plot( eval_angles[beg:end,2], ep.EM.to_dBsm(stars_fld), label="Stars" )
					plt.plot( eval_angles[beg:end,2], ep.EM.to_dBsm(mfie_fld), label="MFIE" )
					
					pltname = f"{case}-{freq}-bf{i_exc+1}-{s_pol}-Sweep{i}"
					plt.title(pltname)
					plt.xlabel("\\phi (radians)")
					plt.ylabel("dBsm")
					plt.legend()
					
					pdf.savefig()
					
					plt.close()


pdf.close()

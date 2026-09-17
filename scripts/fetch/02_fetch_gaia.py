from astroquery.gaia import Gaia
Gaia.ROW_LIMIT = -1
adql = """
SELECT source_id, ra, dec, parallax, parallax_error, parallax_over_error,
       pmra, pmra_error, pmdec, pmdec_error, pmra_pmdec_corr,
       ruwe, astrometric_params_solved, visibility_periods_used,
       ipd_frac_multi_peak, phot_g_mean_mag, bp_rp,
       radial_velocity, radial_velocity_error
FROM gaiadr3.gaia_source
WHERE ra BETWEEN 160.60 AND 162.18 AND dec BETWEEN -60.22 AND -59.27
"""
job = Gaia.launch_job_async(adql, dump_to_file=False)
t = job.get_results()
print("N Gaia =", len(t))
print("with 5p astrometry:", (t['parallax'].mask == False).sum() if hasattr(t['parallax'],'mask') else 'n/a')
t.write("gaia_dr3_carina_field.ecsv", format="ascii.ecsv", overwrite=True)

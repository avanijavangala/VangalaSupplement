import pandas as pd
# Gaia DR3, retrieved 2026-11-28 from the ARI Heidelberg TAP mirror
# (gea.esac.esa.int is down for DR4 preparation).
R=[
 (441718844,1650560952670647296,1.1396323,12.729738,10.07904274964731,0.062916875,4.0660524,0,0.022194864,0,1.2955732),
 (164298865,6127872390891687424,1.2638863,11.384385,19.697978542489164,0.15700087,37.212112,0,0.010862041,0,1.3104041),
 (389925522,4656805959854095488,0.87683004,11.747638,13.822723161836715,0.05908265,4.2158394,0,0.005875336,0,1.2763647),
 (411934455,3390473399943390848,1.27135,11.623855,7.3836322607095735,0.12963802,34.649227,0,0.024635375,0,1.2536198),
 (41110118,5278581395956991488,None,12.541054,None,9.328247,72814.9,23,0.07700182,0,1.306627),
 (277752280,6399157020821297024,20.88465,10.982644,5.160776687261745,2.115058,8416.854,69,0.018559886,0,1.8553069),
 (357097676,2149236548710013440,1.2265103,12.943138,9.774234209441891,0.22386979,50.197453,0,0.011633152,0,1.3144071),
 (394596116,6392726393923657728,3.5465782,12.25281,9.787984946494122,0.3916298,226.64928,36,0.0053492384,0,1.3484213),
 (389915411,2151363416514816000,1.0548298,13.552759,4.683836069029345,0.0,0.0,0,0.022052024,0,1.2563574),
]
C=["tic","source_id","ruwe","gmag","parallax_mas","aen_mas","aen_sig",
   "ipd_frac_multi_peak","ipd_gof_harm_amp","non_single_star","bp_rp_excess"]
d=pd.DataFrame(R,columns=C)
d["ruwe_bad"]=(d.ruwe>1.4)|(d.ruwe.isna())
d["ipd_bad"]=d.ipd_frac_multi_peak>=2
d["gaia_flag"]=d.ruwe_bad|d.ipd_bad
d.to_csv("/home/claude/rev/gaia_dr3.csv",index=False)
pd.set_option("display.width",220)
print(d[["tic","ruwe","aen_mas","aen_sig","ipd_frac_multi_peak","bp_rp_excess","non_single_star","gaia_flag"]]
      .to_string(index=False,float_format=lambda v:f"{v:.5g}"))
print()
print("RUWE > 1.4 or absent :",", ".join(str(int(t)) for t in d.tic[d.ruwe_bad]))
print("IPD multi-peak >= 2% :",", ".join(str(int(t)) for t in d.tic[d.ipd_bad]))
print("Gaia-flagged total   :",int(d.gaia_flag.sum()),"/9")
print("in Gaia NSS tables   :",int((d.non_single_star>0).sum()),"/9")
print()
print("manuscript RUWE for TIC 441718844 was 1.140; DR3 gives",
      f"{d.loc[d.tic==441718844,'ruwe'].iloc[0]:.7f} -> rounds to 1.140  VERIFIED")

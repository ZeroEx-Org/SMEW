# SPDX-License-Identifier: AGPL-3.0-only
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 16 14:34:44 2019
"""

import numpy as np
import smew
from scipy.optimize import fsolve

# THE TEMPERATURE OF THE INITIAL CONDITION (T_K, every helper below).
#
# Each helper converts between exchange fractions and dissolved aluminium through
# the hydrolysis ladder. Without T_K that is smew.K_Al's fixed set (Weil & Brady,
# pK 5, 5.1, 6.7, 6.2), while biogeochem_balance steps with the temperature-
# dependent phreeqc.dat set (Nordstrom et al. 1990, doi:10.1021/bk-1990-0416.ch031,
# as tabulated in WATEQ4F, Ball & Nordstrom 1991, doi:10.3133/ofr91183) since P5b.
# The two disagree by 0.13 (K3) and 0.48 (K4) log units even AT 25 C, and by up to
# ~2 log units on the cumulative constants at soil temperatures. So an initial
# state built here was not in equilibrium with the model's own first step:
# dissolved Al moved by 70 % in step 1 of the synthetic case with nothing else
# happening, and S1's limiter acted on that artifact as if it were chemistry.
#
# Pass T_K = temp_soil[0] + 273.15 -- the temperature biogeochem_balance starts
# at -- and the ladder is the model's. None keeps the fixed set, bit-identical to
# every result produced before.

#------------------------------------------------------------------------------
 # conc to CEC fractions
    
def conc_to_f_CEC(conc_in,pH_in,soil,conv_mol,conv_Al, T_K=None):
            
    #constants 
    K_CEC = smew.K_GT_CEC(soil,conv_mol) #CEC Gaines-Thomas
    [K_Ca_Mg, K_Ca_K, K_Ca_Na, K_Ca_Al, K_Ca_H] = K_CEC
    [K1, K2, K3, K4] = smew.K_Al(conv_mol, T_K) #Al speciation
    
    # cations (mol-conv/l)
    [Ca, Mg, K, Na, Al_w] = conc_in
    H = 10**(-pH_in)*conv_mol 
    
    # aluminium speciation
    Al=(H**4/(H**4+H**3*K1+H**2*K1*K2+H*K1*K2*K3+K1*K2*K3*K4))*Al_w #mol-conv/l
        
    # CEC saturation, G-T convenction
    def eqf_Ca(p): #CEC Calcium (solvability eq is sum of fractions=1)
        f_Ca = p
        return(1-(f_Ca+(Al/conv_Al)*((f_Ca**3/(K_Ca_Al*Ca**3))**(1/2))+Mg*(f_Ca/(K_Ca_Mg*Ca))+Na*((f_Ca/(K_Ca_Na*Ca))**(1/2))+K*((f_Ca/(K_Ca_K*Ca))**(1/2))+H*((f_Ca/(K_Ca_H*Ca))**(1/2))))
    
    #CEC fractions
    f_Ca = fsolve(eqf_Ca, 0.2) 
    f_Al = (Al/conv_Al)*((f_Ca**3/(K_Ca_Al*Ca**3))**(1/2))
    f_Mg = Mg*(f_Ca/(K_Ca_Mg*Ca))
    f_Na = Na*((f_Ca/(K_Ca_Na*Ca))**(1/2))
    f_K = K*((f_Ca/(K_Ca_K*Ca))**(1/2))
    f_H = H*((f_Ca/(K_Ca_H*Ca))**(1/2))
    
    f_CEC_in = [f_Ca, f_Mg, f_K, f_Na, f_Al, f_H]
                                          
    return(f_CEC_in, K_CEC)

#------------------------------------------------------------------------------
 # CEC fractions to conc 
    
def f_CEC_to_conc(f_CEC_in, pH_in, soil, conv_mol,conv_Al, T_K=None, K_CEC=None):
    # K_CEC: optional [K_Ca_Mg, K_Ca_K, K_Ca_Na, K_Ca_Al, K_Ca_H] (e.g. from
    # calibrate_K_CEC) in place of the texture-class table; soil is then unused.
            
    #pH
    H = 10**(-pH_in)*conv_mol 
    
    #constants 
    K_CEC = smew.K_GT_CEC(soil,conv_mol) if K_CEC is None else list(K_CEC) #CEC Gaines-Thomas
    [K_Ca_Mg, K_Ca_K, K_Ca_Na, K_Ca_Al, K_Ca_H] = K_CEC
    [K1, K2, K3, K4] = smew.K_Al(conv_mol, T_K) #Al speciation

    #f_CEC [-]
    [f_Ca, f_Mg, f_K, f_Na, f_Al, f_H] = f_CEC_in
       
    #estimates of concentrations
    Ca = (f_Ca/K_Ca_H)*(H/f_H)**2
    Mg = (Ca/f_Ca)*K_Ca_Mg*f_Mg
    K = ((Ca/f_Ca)*K_Ca_K)**(1/2)*f_K
    Na = ((Ca/f_Ca)*K_Ca_Na)**(1/2)*f_Na
    Al = ((Ca/f_Ca)**3*K_Ca_Al)**(1/2)*f_Al*conv_Al
    
    Al_w=Al/(H**4/(H**4+H**3*K1+H**2*K1*K2+H*K1*K2*K3+K1*K2*K3*K4))   
         
    conc_in = [Ca, Mg, K, Na, Al_w]
    K_CEC = [K_Ca_Mg, K_Ca_K, K_Ca_Na, K_Ca_Al, K_Ca_H]
        
    return(conc_in, K_CEC)

#------------------------------------------------------------------------------
 # Input: Total (Ca, Mg, K, Na) and CEC base saturation (or acid saturation, f_H+f_Al)
    
def total_to_f_CEC_and_conc(total_in, pH_in, f_acid, s, soil, n,Zr,CEC_tot,conv_mol,conv_Al, T_K=None):

    #constants 
    K_CEC = smew.K_GT_CEC(soil, conv_mol) #CEC Gaines-Thomas
    [K_Ca_Mg, K_Ca_K, K_Ca_Na, K_Ca_Al, K_Ca_H] = K_CEC
    [K1, K2, K3, K4] = smew.K_Al(conv_mol, T_K) #Al speciation

    # total (mol-conv/m2)
    [Ca_tot, Mg_tot, K_tot, Na_tot] = total_in
    H = 10**(-pH_in)*conv_mol 

    def equations(p):
        Al_w, Al, Al_tot, Mg, Ca, Na, K, f_Mg, f_Na, f_K, f_Ca, f_Al, f_H = p

        return(Al_w*n*Zr*s[0]*1000+(f_Al/3)*CEC_tot*conv_Al-Al_tot,\
               Al-(H**4/(H**4+H**3*K1+H**2*K1*K2+H*K1*K2*K3+K1*K2*K3*K4))*Al_w,\
               Mg*n*Zr*s[0]*1000+f_Mg/2*CEC_tot-Mg_tot,\
               Ca*n*Zr*s[0]*1000+f_Ca/2*CEC_tot-Ca_tot,\
               Na*n*Zr*s[0]*1000+f_Na*CEC_tot-Na_tot,\
               K*n*Zr*s[0]*1000+f_K*CEC_tot-K_tot,\
               f_Al - (Al/conv_Al)*(f_Ca**3/(K_Ca_Al*Ca**3))**(1/2),\
               f_H - H*(f_Ca/(K_Ca_H*Ca))**(1/2),\
               f_H + f_Al - f_acid,\
               f_Mg - Mg*(f_Ca/(K_Ca_Mg*Ca)),\
               f_Na - Na*(f_Ca/(K_Ca_Na*Ca))**(1/2),\
               f_K - K*(f_Ca/(K_Ca_K*Ca))**(1/2),\
               1-(f_Ca+f_Al+f_Mg+f_Na+f_K+f_H))   
    
    #initial guess
    f_Ca0 = 0.8*(1 - f_acid)
    f_Mg0 = 0.1*(1 - f_acid)
    f_K0 = 0.05*(1 - f_acid)
    f_Na0 = 0.05*(1 - f_acid)
    f_H0 = f_acid*0.3
    f_Al0 = f_acid*0.7
    Mg0 = (Mg_tot-f_Mg0/2*CEC_tot)/(n*Zr*s[0]*1000)
    Ca0 = (Ca_tot-f_Ca0/2*CEC_tot)/(n*Zr*s[0]*1000)
    Na0 = (Na_tot-f_Na0*CEC_tot)/(n*Zr*s[0]*1000)
    K0 = (K_tot-f_K0*CEC_tot)/(n*Zr*s[0]*1000)
    Al0 = (f_Al0*conv_Al)*((K_Ca_Al*Ca0**3)/f_Ca0**3)**(1/2)
    Al_w0 = Al0/(H**4/(H**4+H**3*K1+H**2*K1*K2+H*K1*K2*K3+K1*K2*K3*K4))
    Al_tot0 = (f_Al0/3)*CEC_tot*conv_Al+Al_w0*n*Zr*s[0]*1000

    x0 = np.array([Al_w0, Al0, Al_tot0, Mg0, Ca0, Na0, K0, f_Mg0, f_Na0, f_K0, f_Ca0, f_Al0, f_H0])

    #system solution
    sol = fsolve(equations,x0, xtol=1e-14)
    [Al_w, Al, Al_tot, Mg, Ca, Na, K, f_Mg, f_Na, f_K, f_Ca, f_Al, f_H] = sol

    #K_Ca_Al = (Al/conv_Al/f_Al)**2*(f_Ca/Ca)**3
    #K_Ca_H = (f_Ca/Ca)*(H/f_H)**2
    K_CEC = [K_Ca_Mg, K_Ca_K, K_Ca_Na, K_Ca_Al, K_Ca_H]
    conc_in = [Ca, Mg, K, Na, Al_w] 
    f_CEC_in = [f_Ca, f_Mg, f_K, f_Na, f_Al, f_H]

    return(conc_in, f_CEC_in, K_CEC)

#------------------------------------------------------------------------------
 # Calibration of K constants on coupled f_CEC and conc measurements
    
def f_CEC_and_conc_to_K(f_CEC_in, conc_in, pH_in, soil, conv_mol,conv_Al, T_K=None):
            
    #pH
    H = 10**(-pH_in)*conv_mol 
    
    #f_CEC [-]
    [f_Ca, f_Mg, f_K, f_Na, f_Al, f_H] = f_CEC_in
    
    #conc [-]
    [Ca, Mg, K, Na, Al_w] = conc_in
    
    # Al spec
    [K1, K2, K3, K4] = smew.K_Al(conv_mol, T_K)
    Al=(H**4/(H**4+H**3*K1+H**2*K1*K2+H*K1*K2*K3+K1*K2*K3*K4))*Al_w
    
    #estimates of K constants
    K_Ca_Mg = (f_Ca/Ca)*(Mg/f_Mg)
    K_Ca_K = (f_Ca/Ca)*(K/f_K)**2
    K_Ca_Na = (f_Ca/Ca)*(Na/f_Na)**2
    # Al/f_Al, not f_Al/Al: the inverse of the Mg/K/Na/H pattern above, because eq 11
    # (biogeochem.py, and ic.py's own conc_to_f_CEC) is f_Al = (Al/conv_Al)*(f_Ca^3/(K Ca^3))^(1/2).
    # It read (f_Al/(Al/conv_Al))**2 until 2026-10, so the calibrated K did not reproduce
    # its own calibration data: on the first step the solver moved Al between exchanger and
    # solution by up to 4 orders of magnitude (Projects/MOMBAK, the only caller).
    K_Ca_Al = (f_Ca/Ca)**3*((Al/conv_Al)/f_Al)**2
    K_Ca_H = (f_Ca/Ca)*(H/f_H)**2 
    
    K_CEC = [K_Ca_Mg, K_Ca_K, K_Ca_Na, K_Ca_Al, K_Ca_H]
        
    return(K_CEC)

#------------------------------------------------------------------------------
 # Site calibration from a measured soil solution, with the table as fallback

def K_CEC_charge_balance(f_CEC_in, pH_in, cation_eq, table_soil, conv_mol):
    """Exchange constants for a soil with no measured porewater: the table selectivities
    (Ca-Mg, Ca-K, Ca-Na, Ca-Al from K_GT_CEC(table_soil)) and a Ca-H constant set so that
    the solution the exchanger implies at pH_in carries cation_eq of base-cation charge.

    With f_CEC_to_conc's Gaines-Thomas relations, 2Ca + 2Mg + K + Na = a y^2 + b y with
    y = sqrt(Ca), a = 2(1 + K_Ca_Mg f_Mg/f_Ca), b = (sqrt(K_Ca_K) f_K + sqrt(K_Ca_Na) f_Na)
    / sqrt(f_Ca); so Ca follows in closed form and K_Ca_H = (f_Ca/Ca)(H/f_H)^2.

    cation_eq [mol_c-conv/l]: the t0 alkalinity (pH and soil CO2) plus any background
    strong anions. The table K_Ca_H (acid Dutch soils, pH 3-5) can be orders of magnitude
    off near-neutral limed soils; this is why it, and only it, is set here. Same role as
    calibrate_K_CEC's Ca-H, from charge balance instead of a measured solution.
    f_CEC_in [Ca, Mg, K, Na, Al, H]; pH_in the soil-solution pH. Returns K_CEC (list).
    """
    f_Ca, f_Mg, f_K, f_Na, f_Al, f_H = np.asarray(f_CEC_in, dtype=float)
    if f_Ca <= 0 or f_H <= 0 or not cation_eq > 0:
        raise ValueError("K_CEC_charge_balance needs f_Ca, f_H > 0 and cation_eq > 0")
    K_Ca_Mg, K_Ca_K, K_Ca_Na, K_Ca_Al, _ = smew.K_GT_CEC(table_soil, conv_mol)
    a = 2 * (1 + K_Ca_Mg * f_Mg / f_Ca)
    b = (np.sqrt(K_Ca_K) * f_K + np.sqrt(K_Ca_Na) * f_Na) / np.sqrt(f_Ca)
    y = (-b + np.sqrt(b * b + 4 * a * cation_eq)) / (2 * a)
    H = 10 ** (-pH_in) * conv_mol
    K_Ca_H = (f_Ca / y ** 2) * (H / f_H) ** 2
    return [K_Ca_Mg, K_Ca_K, K_Ca_Na, K_Ca_Al, K_Ca_H]


def calibrate_K_CEC(f_CEC_in, conc_in, pH_in, table_soil, conv_mol, conv_Al, T_K=None):
    """Exchange constants from paired exchanger fractions and porewater, per cation.

    f_CEC_and_conc_to_K needs both f and conc of a cation; where one is missing this
    keeps the texture-class value K_GT_CEC(table_soil) (table_soil: any class in the
    table, e.g. "sandy loam" for the sand group). Ca-H is always calibrated: it sets
    the solution Ca from the exchanger at the given pH (f_CEC_to_conc), and the
    table value can be orders of magnitude off a given soil.

    A cation measured in solution but not on the exchanger (Na at ESALQ: f_Na = 0)
    gets f_Na from the table constant and the solution, taken from f_Ca. f_Na = 0
    with Na = 0 is degenerate for the log-variable solver in biogeochem (it fails on
    the first large rain), so measured traces matter.

    f_CEC_in [Ca, Mg, K, Na, Al, H], conc_in [Ca, Mg, K, Na, Al_w] in model units
    (mol-conv/l, Al_w in conv_Al units), pH_in the soil-solution pH.
    Returns (f_CEC, K_CEC, calibrated): fractions (summing to 1), the constants, and
    a dict naming which constants were calibrated.
    """
    f = np.array(f_CEC_in, dtype=float)
    c = np.array(conc_in, dtype=float)
    if f[0] <= 0 or c[0] <= 0 or f[5] <= 0:
        raise ValueError("calibrate_K_CEC needs f_Ca, Ca and f_H > 0")
    table = list(smew.K_GT_CEC(table_soil, conv_mol))
    # Na: measured in solution, not on the exchanger -> f_Na from the table constant
    if f[3] <= 0 and c[3] > 0:
        f_Ca0 = f[0]                      # f_Na is taken from f_Ca, which it depends on
        for _ in range(50):
            f[3] = c[3] / np.sqrt((c[0] / (f_Ca0 - f[3])) * table[2])
        f[0] = f_Ca0 - f[3]
    safe_f = np.where(f > 0, f, 1.0)
    safe_c = np.where(c > 0, c, 1.0)
    cal = smew.f_CEC_and_conc_to_K(safe_f, safe_c, pH_in, table_soil, conv_mol, conv_Al, T_K)
    names = ["Ca_Mg", "Ca_K", "Ca_Na", "Ca_Al", "Ca_H"]
    have = [f[1] > 0 and c[1] > 0, f[2] > 0 and c[2] > 0, f_CEC_in[3] > 0 and c[3] > 0,
            f[4] > 0 and c[4] > 0, True]
    K_CEC = [cal[j] if have[j] else table[j] for j in range(5)]
    return f / f.sum(), K_CEC, dict(zip(names, have))


#------------------------------------------------------------------------------
 # Input: Total (Ca, Mg, K, Na) and Al_w
    
def Kelland(total_in, pH_in, conc_in, s, soil, n,Zr,CEC_tot,conv_mol,conv_Al, T_K=None):

    #constants 
    K_CEC = smew.K_GT_CEC(soil, conv_mol) #CEC Gaines-Thomas
    [K_Ca_Mg, K_Ca_K, K_Ca_Na, K_Ca_Al, K_Ca_H] = K_CEC
    [K1, K2, K3, K4] = smew.K_Al(conv_mol, T_K) #Al speciation

    # known (mol-conv/m2)
    [Ca_tot, Mg_tot, K_tot, Na_tot] = total_in
    [Ca, Mg, K, Na, Al_w] = conc_in
    H = 10**(-pH_in)*conv_mol
    Al=(H**4/(H**4+H**3*K1+H**2*K1*K2+H*K1*K2*K3+K1*K2*K3*K4))*Al_w

    #CEC
    f_Mg = (Mg_tot - Mg*n*Zr*s[0]*1000)*2/CEC_tot
    f_K = (K_tot - K*n*Zr*s[0]*1000)*2/CEC_tot
    f_Na = (Na_tot - Na*n*Zr*s[0]*1000)/CEC_tot
        
    def equations(p):
        Al_tot, CaCO3,  f_Al, f_H, f_Ca = p

        return(Al_w*n*Zr*s[0]*1000+(f_Al/3)*CEC_tot*conv_Al-Al_tot,\
               Ca*n*Zr*s[0]*1000+f_Ca/2*CEC_tot+CaCO3-Ca_tot,\
               f_Al - (Al/conv_Al)*(f_Ca**3/(K_Ca_Al*Ca**3))**(1/2),\
               f_H - H*(f_Ca/(K_Ca_H*Ca))**(1/2),\
               1-(f_Ca+f_Al+f_Mg+f_Na+f_K+f_H))   
    
    #initial guess
    f_H0 = 1e-3
    f_Al0 = 1e-3
    f_Ca0 = 0.8*(1 - f_H0 + f_Al0)
    Al_tot0 = (f_Al0/3)*CEC_tot*conv_Al+Al_w*n*Zr*s[0]*1000
    CaCO30 = Ca_tot-Ca*n*Zr*s[0]*1000+f_Ca0/2*CEC_tot   

    x0 = np.array([Al_tot0, CaCO30, f_Al0, f_H0, f_Ca0])

    #system solution
    sol = fsolve(equations,x0, xtol=1e-14)
    [Al_tot, CaCO3,  f_Al, f_H, f_Ca] = sol

    #estimating soil-dependent K_CEC
    K_Ca_Mg = (f_Ca/Ca)*(Mg/f_Mg)
    K_Ca_K = (f_Ca/Ca)*(K/f_K)**2
    K_Ca_Na = (f_Ca/Ca)*(Na/f_Na)**2
    K_CEC = [K_Ca_Mg, K_Ca_K, K_Ca_Na, K_Ca_Al, K_Ca_H]
    
    conc_in = [Ca, Mg, K, Na, Al_w] 
    f_CEC_in = [f_Ca, f_Mg, f_K, f_Na, f_Al, f_H]

    return(conc_in, f_CEC_in, K_CEC, CaCO3)

#------------------------------------------------------------------------------
 # Amann et al., fractions and Mg conc 
    
def Amann(f_CEC_in, pH_in, Mg_in, soil, conv_mol,conv_Al, T_K=None):
            
    #pH
    H = 10**(-pH_in)*conv_mol 
    
    #constants 
    K_CEC = smew.K_GT_CEC(soil,conv_mol) #CEC Gaines-Thomas
    [K_Ca_Mg, K_Ca_K, K_Ca_Na, K_Ca_Al, K_Ca_H] = K_CEC
    [K1, K2, K3, K4] = smew.K_Al(conv_mol, T_K) #Al speciation

    #f_CEC [-]
    [f_Ca, f_Mg, f_K, f_Na, f_Al, f_H] = f_CEC_in
       
    #conc from measurements
    Mg = Mg_in
        
    #estimates of concentrations
    Ca = (Mg/f_Mg)/K_Ca_Mg*f_Ca
    K = ((Ca/f_Ca)*K_Ca_K)**(1/2)*f_K
    Na = ((Ca/f_Ca)*K_Ca_Na)**(1/2)*f_Na
    Al = ((Ca/f_Ca)**3*K_Ca_Al)**(1/2)*f_Al*conv_Al
    
    Al_w=Al/(H**4/(H**4+H**3*K1+H**2*K1*K2+H*K1*K2*K3+K1*K2*K3*K4))
    
    #estimates of K_CEC
    K_Ca_H = (f_Ca/Ca)*(H/f_H)**2      
         
    conc_in = [Ca, Mg, K, Na, Al_w]
    K_CEC = [K_Ca_Mg, K_Ca_K, K_Ca_Na, K_Ca_Al, K_Ca_H]
        
    return(conc_in, K_CEC)


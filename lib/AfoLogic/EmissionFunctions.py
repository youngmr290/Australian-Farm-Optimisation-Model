"""
This module contains functions that parametrise the emission components of the model.

The NIR method is based on National Inventory Report 2022 - (Published_April 2024)
which is compatible with v2.6 of the SB-GAF tool and v11.1 of G-GAF tool from PICCC.


author: Young



"""
import numpy as np

from . import UniversalInputs as uinp
from . import PropertyInputs as pinp
from . import StructuralInputs as sinp
from . import FeedsupplyFunctions as fsfun

def f_stock_ch4_animal_bc(ch, intake_f, intake_s, md_solid, level):
    '''
    Animal component of the Blaxter and Clapperton method for CH4 production - linked to the animal DVs.
    This is best linked to the animal DVs because the value varies with the level of feeding which is not known
    if it were connected to the feed-stuff. However, it does require an estimate of the M/D of the feed being consumed
    which is an optimised variable. However, a reasonable approximation is available from the M/D of the feed that
    generated the animal profile.

    Note, in Blaxter and Clapperton 1965 there is an error in table 5 (it should be b=2.37-0.05D (required to make figure 3 work))
    and there is an error CH4 equation derived from table 4 and 5. It should be CH4 (kcal/100kcal of feed [gross energy]) = 1.30 + 0.112D + L (2.37 -0.05D).
    In the 2012 tech paper these error were fixed. This is the equation used below.

    Note 2: When they are lactating the ewes intake doubles (or more) and there is a corresponding increase in the
    energy expended on producing milk. So should the extra intake be counted as higher L and therefore reduce
    emissions per unit of intake. Or if there is no change in weight are they still considered to be at maintenance
    and hence high emissions per unit of intake? This is not mentioned in B&C. Currently assuming that level of feeding
    is relative to energy used for maintenance functions and doesn't include the energy used for milk production.


    :param ch: methane parameters
    :param intake_f: herb intake (kg)
    :param intake_s: supplement intake (kg)
    :param md_solid:
    :param level: the amount of feed consumed divided by the amount required when energy retention is zero, that
                  is the amount required at maintenance (level=0 at maint).
    :return: kg of methane produced per day - animal component
    '''

    ##Methane production total - this includes a feed component that is calculated elsewhere and hooked to feed activities
    ## not used just here to show the full equation
    # ch4_total_mj = ch[1, ...] * (intake_f + intake_s) * ((ch[2, ...] + ch[3, ...] * md_solid) + (level + 1) * (ch[4, ...] - ch[5, ...] * md_solid))

    ##Methane production animal component
    ch4_animal_mj = ch[1, ...] * (intake_f + intake_s) * (level + 1) * (ch[4, ...] - ch[5, ...] * md_solid)

    ##convert from mj of methane to kg
    ch4_energy_density = 52.5 #energy density of methane is 50–55.5 MJ/kg
    ch4_animal_kg = ch4_animal_mj / ch4_energy_density
    return ch4_animal_kg


def f_stock_ch4_feed_bc(intake, md):
    '''
    Feed component of the Blaxter and Clapperton method for CH4 production - linked to the feed-stuff DVs.
    This is best linked to the feed-stuff DVs because the value varies with M/D and this is only an estimate when
    emissions are calculated for the animal component of the emissions.

    Note, in Blaxter and Clapperton 1965 there is an error in table 5 (it should be b=2.37-0.05D (required to make figure 3 work))
    and there is an error CH4 equation derived from table 4 and 5. It should be CH4 (kcal/100kcal of feed [gross energy]) = 1.30 + 0.112D + L (2.37 -0.05D).
    In the 2012 tech paper these error were fixed. This is the equation used below.

    :param intake: dry matter intake of the feed-stuff decision variable (kg).
    :param md:
    :return: kg of methane produced per x intake - feed component
    '''
    ch = uinp.parameters['i_ch_c2'][:,0] #slice c2 use the first genotype (note the methane params are currently the same for all genotypes)
    ch4_feed_mj = ch[1] * (intake) * (ch[2] + ch[3] * md)

    ##convert from mj of methane to kg
    ch4_energy_density = 52.5 #energy density of methane is 50–55.5 MJ/kg
    ch4_feed_kg = ch4_feed_mj / ch4_energy_density
    return ch4_feed_kg


def f_stock_ch4_feed_nir(intake, dmd):
    '''
    Calculates the component of livestock methane emissions linked to feed activities, using the methods documented
    in the National Greenhouse Gas Inventory Report.

    livestock produce methane from both enteric fermentation and anaerobic digestion of manure.
    The amount of emissions are effected by both
    livestock factors (e.g. age, relative size, EBG) and feed factors (e.g. quality, protein content, intake).
    Thus, in AFO the NIR equations are split between livestock and feed activities for improve accuracy.

    The NIR equations for livestock methane emissions are as follows:
    
    - Methane production from enteric fermentation (M): M = I x 0.0188 + 0.00158
    - Methane production from manure (M): M = I × (1 − DMD + UE) × (1 − A) × B0 × ρ × Σ(MMS_m × MCF_m)
    
    :param intake: dry matter intake
    :param dmd:
    :return:
    '''
    ##inputs
    ash_fraction = uinp.emissions['i_sheep_manure_ash_fraction']
    urinary_energy_fraction = uinp.emissions['i_sheep_manure_urinary_energy_fraction']
    b0 = uinp.emissions['i_sheep_manure_b0']
    methane_density = uinp.emissions['i_ch4_density_kg_m3']
    mms_lagoon = pinp.emissions['i_sheep_manure_mms_lagoon']
    mcf_paddock = pinp.emissions['i_sheep_manure_mcf_paddock']
    mcf_lagoon = pinp.emissions['i_sheep_manure_mcf_lagoon']

    ##methan production
    ###Enteric methane production per kg of feed eaten (M): M = I x 0.0188 + 0.00158
    ### note the fixed (0.00158) component is accounted for in the stock part of the equation.
    ch4_enteric = intake * 0.0188
    ###Methane production from manure per kg of feed eaten (M): M = I x (1 - DMD) x EFT
    mms_paddock = 1 - mms_lagoon
    weighted_mcf = mms_paddock * mcf_paddock + mms_lagoon * mcf_lagoon
    volatile_solids = intake * (1 - dmd + urinary_energy_fraction) * (1 - ash_fraction)
    ch4_manure = volatile_solids * b0 * methane_density * weighted_mcf

    ###total methane
    ch4 = ch4_manure + ch4_enteric

   ##return methane emissions. These are converted to co2 equivalents at a later stage.
    return ch4


def f_stock_ch4_animal_nir():
    '''
    Calculates the component of livestock methane emissions linked to stock activities, using the methods documented
    in the National Greenhouse Gas Inventory Report.

    livestock produce methane from both enteric fermentation and anaerobic digestion of manure.
    The amount of emissions are effected by both
    livestock factors (e.g. age, relative size, EBG) and feed factors (e.g. quality, protein content, intake).
    Thus, in AFO the NIR equations are split between livestock and feed activities for improve accuracy.

    The NIR equations for livestock methane emissions are as follows:

    - Methane production from enteric fermentation (M): M = I x 0.0188 + 0.00158
    - Methane production from manure (M): M = I × (1 − DMD + UE) × (1 − A) × B0 × ρ × Σ(MMS_m × MCF_m)

    At the moment milk consumption does not contribute to methane from either enteric fermentation or
    manure decomposition (likely not a big issue since it would be of a small magnitude).

    :return: methane production kg/d that is linked to the livestock decision variable.
    '''

    ##Fixed daily methane production. This part of the equation is not linked to feed intake. Essentially the methane emitted by an animal each day irrelevant of feed intake.
    ##Methane production from feed intake e.g. pasture is accounted for in the feed emission function.
    ch4_fixed = 0.00158

    return ch4_fixed


def f_methane_reduction(ch4, methane_yield, methane_capture):
    '''
    Apply a methane-yield scalar and calculate the metabolisable energy captured
    from avoided methane losses.

    :param ch4: base methane production in kg.
    :param methane_yield: scalar on methane production. 0.8 means 20% less methane.
    :param methane_capture: proportion of avoided methane energy captured by the animal.
    :return: adjusted methane kg, captured energy MJ.
    '''
    ch4_adjusted = ch4 * methane_yield
    ch4_saved = ch4 - ch4_adjusted
    ch4_energy_density = 52.5
    me_saved = ch4_saved * ch4_energy_density * methane_capture
    return ch4_adjusted, me_saved


def f_sheep_excreta_ef_prp():
    """Return the direct sheep excreta factor in kg N2O-N per kg excreted N."""
    climate_zone = pinp.emissions.get('i_sheep_excreta_climate_zone')
    ef_prp_c2 = uinp.emissions.get('i_sheep_excreta_ef_prp_c')
    if climate_zone is None or ef_prp_c2 is None:
        return pinp.emissions['i_sheep_excreta_ef_prp']

    # Climate zone is independent of the fertiliser rainfall and leaching inputs.
    return ef_prp_c2[int(climate_zone)]  # 0 = dry, 1 = wet


def f_stock_n2o_feed_nir(intake, cp):
    '''
    Calculates the component of livestock nitrous oxide emissions linked to feed activities, using the methods documented
    in VEERG.

    livestock produce nitrous oxide emissions from several exchanges:

        1. the combined nitrification-denitrification process that
           occurs on the nitrogen in manure.
        2. atmospheric deposition due to ammonia released from the volatilization of dung/urine which increases
           nitrogen in the nitrogen cycle and therefore increase nitrogen deposition which produces some n2o when interacts with the earth.
        3. runoff and leaching of nitrogen in dung and urine.

    The amount of emissions are effected by both livestock factors (e.g. age, relative size, EBG) and
    feed factors (e.g. protein content, intake). Thus, AFO splits the excreted nitrogen balance between feed and animal
    activities. Feed activities supply nitrogen from solid feed. Animal
    activities add nitrogen from milk consumed and subtract nitrogen retained
    in milk produced, wool and body tissue. Together they give:

        N_excreted = N_solid_feed + N_milk_consumed - N_retained

    This function calculates N_solid_feed = intake * cp / 6.25, where 6.25
    converts crude protein mass to nitrogen mass. Three emission pathways
    are applied to this contribution:

        Direct N2O = N_solid_feed * EF_PRP * Cg
        Deposition N2O = N_solid_feed * FracGASM * EF_deposition * Cg
        Leaching N2O = N_solid_feed * FracWET * FracLEACH
                       * property_leach_factor * EF_leach * Cg


    :param intake: Solid feed consumed per unit of feed activity (kg DM).
    :param cp: Crude protein fraction of solid feed (kg protein/kg DM).
    :return: kg N2O per unit of feed activity, before conversion to CO2e.

    '''
    ##inputs
    ef_prp = f_sheep_excreta_ef_prp()
    cg_n2o = uinp.emissions['i_cf_n2o']  # 44/28 - weight conversion factor of Nitrogen (molecular weight 28) to Nitrous oxide (molecular weight 44)
    EF_atmos_deposition = uinp.emissions['i_ef_atmos_deposition_manure'] #emision factor for atmospheric deposition of animal waste on non-irrigated pastures.
    FracGASM = uinp.emissions['i_FracGASM_manure'] #fraction of animal waste N volatilised
    FracWET = uinp.emissions['i_FracWET_manure'] #fraction of N available for leaching and runoff
    FracLEACH = uinp.emissions['i_FracLEACH_manure'] #fraction of N lost through leaching and runoff

    ##Direct N2O from dung and urine deposited on soil
    crude_protein_solids = intake * cp
    n_from_solids = crude_protein_solids / 6.25
    n2o_direct = n_from_solids * ef_prp * cg_n2o

    ##Indirect N2O from nitrogen that volatilises and is redeposited
    n2o_atmospheric_deposition = f_n2o_atmospheric_deposition(n_from_solids, EF_atmos_deposition, FracGASM)

    ##Indirect N2O from nitrogen lost through leaching and runoff
    n2o_leach = f_n2o_leach_runoff(n_from_solids, FracWET, FracLEACH)

    ##return nitrous oxide emissions linked to the feed decision variables. These are converted to co2 equivalents at a later stage.
    return n2o_direct + n2o_atmospheric_deposition + n2o_leach


def f_stock_n2o_animal_nir(cl, cg, d_cfw, d_muscle, d_viscera, mp=0, mc=0):
    '''
    Calculates the component of livestock nitrous oxide emissions linked to animal activities, using the methods documented
    in VEERG.

    livestock produce nitrous oxide emissions from several exchanges:

        1. the combined nitrification-denitrification process that
           occurs on the nitrogen in manure.
        2. atmospheric deposition due to ammonia released from the volatilization of dung/urine which increases
           nitrogen in the nitrogen cycle and therefore increase nitrogen deposition which produces some n2o when interacts with the earth.
        3. runoff and leaching of nitrogen in dung and urine.

    The amount of emissions are affected by both livestock factors (e.g. body protein gain) and
    feed factors (e.g. quality, protein content, intake). Thus, AFO adds nitrogen from solid feed in f_stock_n2o_feed_nir(). This
    function adds nitrogen from milk consumed and deducts nitrogen retained
    in milk produced, clean wool and body tissue:

        Milk consumed (kg/day) = mc / cl[6]
        Milk produced (kg/day) = mp / cl[6]
        Body protein gain = d_muscle * cg[27, ...] + d_viscera * cg[28, ...]
        N_milk_consumed = 0.045 * milk consumed / 6.25
        N_retained = (0.045 * milk produced + 0.84 * d_cfw
                      + body protein gain) / 6.25
        N_animal = N_milk_consumed - N_retained

    The milk and tissue quantities come from AFO's stock generator. The
    direct N2O contribution is N_animal * EF_PRP * Cg, using the same
    VEERG climate-specific factor as the solid-feed function. The indirect
    contributions use AFO's existing deposition and leaching calculations.

    N_animal can be negative because this is one part of the nitrogen
    balance. Keep its sign so retention reduces emissions when the feed
    and animal contributions are added.

    :param cl: Lactation parameters. cl[6] is milk energy content
        (MJ per kg of wet milk).
    :param cg: Growth parameters. Rows 27 and 28 convert fresh muscle
        and viscera weight changes to protein gain, respectively.
    :param d_cfw: Clean fleece growth (kg/head/day).
    :param d_muscle: Change in fresh muscle weight (kg/head/day).
    :param d_viscera: Change in fresh viscera weight (kg/head/day).
    :param mp: Energy in milk produced (MJ/head/day).
    :param mc: Energy in milk consumed (MJ/head/day).
    :return: Animal contribution in kg N2O per head per day.

    '''
    ##inputs
    ef_prp = f_sheep_excreta_ef_prp()
    cg_n2o = uinp.emissions['i_cf_n2o']  # 44/28 - weight conversion factor of Nitrogen (molecular weight 28) to Nitrous oxide (molecular weight 44)
    EF_atmos_deposition = uinp.emissions['i_ef_atmos_deposition_manure'] #emision factor for atmospheric deposition of animal waste on non-irrigated pastures.
    FracGASM = uinp.emissions['i_FracGASM_manure'] #fraction of animal waste N volatilised
    FracWET = uinp.emissions['i_FracWET_manure'] #fraction of N available for leaching and runoff
    FracLEACH = uinp.emissions['i_FracLEACH_manure'] #fraction of N lost through leaching and runoff

    ##Convert milk production and consumption from MJ/day to kg/day
    me_milk = cl[6] #ME / kg used to convert mp2 to kg of wet milk
    MP = mp/me_milk #milk production kg/d - need to convert mp2 from Mj/d to kg by dividing by ME
    MC = mc/me_milk#milk intake - not the same as MP because of multiples - need to convert mp2 from Mj/d to kg by dividing by ME

    ##Protein supplied by milk consumed. Wet milk is 4.5% protein
    crude_protein_milk = 0.045 * MC
    n_from_milk = crude_protein_milk / 6.25

    ##Subtract protein exported in milk and retained in clean wool and body tissue. Clean wool is taken as 84% protein.
    body_protein_gain = d_muscle * cg[27, ...] + d_viscera * cg[28, ...]
    protein_retained = 0.045 * MP + 0.84 * d_cfw + body_protein_gain
    n_retained = protein_retained / 6.25

    ##Combined with the solid-feed term, this gives: N_excreted = N_from_solids + N_from_milk - N_retained.
    n_animal_component = n_from_milk - n_retained
    n2o_direct = n_animal_component * ef_prp * cg_n2o

    ##Nitrous oxide production from atmospheric deposition due to dung and urine - animal component of equation
    n2o_atmospheric_deposition = f_n2o_atmospheric_deposition(n_animal_component, EF_atmos_deposition, FracGASM)

    ##Nitrous oxide production from atmospheric deposition due to dung and urine - animal component of equation
    n2o_leach = f_n2o_leach_runoff(n_animal_component, FracWET, FracLEACH)

    ##return nitrous oxide emissions per day. These are converted to co2 equivalents at a later stage.
    return n2o_direct + n2o_atmospheric_deposition + n2o_leach


def f_crop_residue_n2o_nir(residue_dm, F, decay_before_burning):
    '''
    Nitrous oxide and methane emissions from crop residues:

        1. the combined nitrification-denitrification process that
           occurs on the nitrogen returned to soil from residues.
        2. Burning of crop residues.
        3. runoff and leaching of nitrogen returned to soil from residues.

    These parameters are hooked up to both the residue production at harvest (+ve) and consumption (-ve) decision variables.
    The AFO equation is a simplified version of the NIR formula below
    because the decision variables are already represented in dry matter and account for removal.

    Mass of N in crop residues returned to soil: M = (P x Rag x (1- F - FFOD) x DM x NCag) +(P x Rag x Rbg x DM x NCbg)

        - P = annual production of crop
        - Rag = residue to crop ratio
        - Rbg = below ground-residue to above ground residue ratio
        - DM = dry matter content
        - NCa = nitrogen content of above-ground crop residue
        - NCb = nitrogen content of below-ground crop residue
        - F= fraction of crop residue that is burnt
        - FFOD = fraction of the crop residue that is removed

    The mass of fuel burnt (M): M = P x R x S x DM x Z x F

        - P = annual production of crop
        - R = residue to crop ratio
        - S = fraction of crop residue remaining at burning
        - DM = dry matter content
        - Z = burning efficiency for residue from crop
        - F = fraction of the annual production of crop that is burnt


    Nitrous oxide production from nitrification-denitrification process (E)	E = M x EF x Cg

    Nitrous oxide production from leaching and runoff (E)	E = M x FracWET x FracLEACH x EF x Cg


    :param residue_dm: dry matter mass of residue decision variable.
    :param F: fraction of crop residue that is burnt (ha burnt/ha harvested).
    :param decay_before_burning: fraction of crop residue that is decayed before burning time.
    :return: Nitrous oxide production from nitrification-denitrification process and nitrous oxide production from leaching and runoff.
    '''
    ##inputs
    Rbg_k = uinp.emissions['i_Rbg'] #below ground-residue to above ground residue ratio
    CCa = uinp.emissions['i_CCa'] #carbon mass fraction in crop residue
    NCa = uinp.emissions['i_NCa'] #nitrogen content of above-ground crop residue
    NCb = uinp.emissions['i_NCb'] #nitrogen content of below-ground crop residue
    Cg_n2o = uinp.emissions['i_cf_n2o']  # 44/28 - weight conversion factor of Nitrogen (molecular weight 28) to Nitrous oxide (molecular weight 44)
    Cg_ch4 = uinp.emissions['i_cf_ch4']  # 16/12 - weight conversion factor of Carbon to Methane
    EF = uinp.emissions['i_ef_residue'] #emision factor for break down of N from residue.
    EF_n2o_burning = uinp.emissions['i_ef_n2o_burning'] #emision factor for n2o for burning residue.
    EF_ch4_burning = uinp.emissions['i_ef_ch4_burning'] #emision factor for ch4 for burning residue.
    FracWET = uinp.emissions['i_FracWET_residue'] #fraction of N available for leaching and runoff
    FracLEACH = uinp.emissions['i_FracLEACH_residue'] #fraction of N lost through leaching and runoff
    Z = uinp.emissions['i_Z'] #burning efficiency for residue from crop (fuel burnt/fuel load)

    ##the formulas used here are slightly different to NIR because we are accounting for decay between harvest and burning

    ##The mass of fuel burnt per tonne of residue at the time of the dv (ie harvest or grazing)
    M_burn = F * Z * residue_dm * decay_before_burning

    ##The mass of N in above and below ground crop residues returned to soils (M).
    ## note, it is correct to multiply fraction burnt with both the production and consumption dv's because the input is fraction of stubble burnt after grazing
    M = ((residue_dm - M_burn) * NCa) + (residue_dm * Rbg_k * NCb) * (residue_dm>0) #last bit is to make it so that below ground residue is not included in the consumption call

    ##Nitrous oxide production from nitrification-denitrification process
    n2o_residues = M * EF * Cg_n2o

    ##Nitrous oxide production from leaching and runoff
    n2o_leach = f_n2o_leach_runoff(M, FracWET, FracLEACH)

    ##Nitrous oxide production from burning
    n2o_burning = M_burn * NCa * EF_n2o_burning * Cg_n2o

    ##Methane production from burning
    ch4_burning = M_burn * CCa * EF_ch4_burning * Cg_ch4

    return n2o_residues, n2o_leach, n2o_burning, ch4_burning


def f_pas_residue_n2o_nir(residue_dm, RBG_t, NCAG_t, NCBG_t):
    '''
    Nitrous oxide emissions from pasture residues (green pasture senescence, dry pasture, nap):

        1. the combined nitrification-denitrification process that
           occurs on the nitrogen returned to soil from residues.

    POC is not included atm (because not much poc). To hook it up would require making a new variable that is v_poc_slack
    and then making con_poc_available ==.

    These parameters are hooked up to both the pasture growth and consumption decision variables.
    The AFO equation is a simplified version of the NIR formula below
    because the decision variables are already represented in dry matter and account for removal.

    M = Aikl x FracRenewal x (Yk / 1000) x (1 - FFODik) x NC AGk) + (Aikl x FracRenewal x (Yk / 1000) x RBGk x NC BGk)

        - M = mass of N in pasture residues
        - Aikl = area of pasture (ha)
        - FracRENEWAL = fraction of pasture renewed = 1/ X where X is the average renewal period in years: 10 years for intensive systems and 30 years for other systems
        - Yk = average yield (t DM/ha)
        - RBGk = below ground-residue: above-ground residue ratio
        - NCAGk = N content of above-ground residue
        - NCBGk = N content of below-ground residue
        - FFODik = fraction of pasture yield that is removed

    Nitrous oxide production from nitrification-denitrification process (E)	E = M x EF x Cg

    :param residue_dm: dry matter mass of residue decision variable.
    :param RBG: below ground-residue to above ground residue ratio.
    :param NCAG: nitrogen content of above-ground crop residue.
    :param NCBG: nitrogen content of below-ground crop residue.
    :return: Nitrous oxide production from nitrification-denitrification process and nitrous oxide production from leaching and runoff.
    '''
    ##inputs
    Cg_n2o = uinp.emissions['i_cf_n2o']  # 44/28 - weight conversion factor of Nitrogen (molecular weight 28) to Nitrous oxide (molecular weight 44)
    EF = uinp.emissions['i_ef_residue'] #emision factor for break down of N from residue.
    FracRENEWAL = uinp.emissions['i_FracRENEWAL'] #fraction of pasture renewed = 1/ X where X is the average renewal period in years: 10 years for intensive systems and 30 years for other systems

    ##The mass of N in above and below ground crop residues returned to soils (M).
    M_t = (residue_dm * FracRENEWAL * NCAG_t) + (residue_dm * FracRENEWAL * RBG_t * NCBG_t) * (residue_dm>0) #last bit is to make it so that below ground residue is not included in the consumption call

    ##Nitrous oxide production from nitrification-denitrification process
    n2o_residues_t = M_t * EF * Cg_n2o
    return n2o_residues_t

def f_n2o_atmospheric_deposition(N, ef, FracGASM):
    '''
    Calculate the nitrous oxide production from atmospheric deposition due to ammonia released from volatilization
    which increases nitrogen in the nitrogen cycle and therefore increase nitrogen deposition which
    produces some n2o when interacts with the earth.

    Nitrous oxide production from atmospheric deposition: N x FracGASM x EF x Cg

    :param N: Nitrogen
    :param ef: Emission factor (EF) (Gg N2O-N/GgN)
    :param FracGasm: fraction of N volatilised
    :return:
    '''
    Cg = uinp.emissions['i_cf_n2o']  # 44/28 - weight conversion factor of Nitrogen (molecular weight 28) to Nitrous oxide (molecular weight 44)

    n2o = N * FracGASM * ef * Cg

    return n2o

def f_n2o_leach_runoff(N, FracWET, FracLEACH):
    '''
    Calculate the nitrous oxide production from leaching and runoff of nitrogen in dung and urine.

    Nitrous oxide production from runoff and leaching (N): N = (F + U) x FracWET x FracLEACH x EF x Cg

    :param N: Nitrogen
    :param ef: Emission factor (EF) (Gg N2O-N/GgN)
    :param FracWET: fraction of N available for leaching and runoff
    :param FracLEACH: fraction of N lost through leaching and runoff
    :return:
    '''
    Cg = uinp.emissions['i_cf_n2o']  # 44/28 - weight conversion factor of Nitrogen (molecular weight 28) to Nitrous oxide (molecular weight 44)
    ef = uinp.emissions['i_ef_leach_runoff']  # emission factor for leaching and runoff of N.
    property_leach_factor = pinp.emissions['i_leach_factor']  # factor based on rainfall to scale leaching. Typically zones under 600mm annual rainfall don't leach.

    n2o = N * FracWET * FracLEACH * property_leach_factor * ef * Cg

    return n2o

def f_fuel_emissions(diesel_used):
    '''
    co2, n2o and ch4 emissions from fuel combustion. Assumption in AFO is that all equipment is diesel.

    For some reason in this function, ef also converts to co2e.

    :param diesel_used: L of diesel used by one unit of a given decision variable.
    :return: kg of co2e
    '''

    co2e_ef_diesel_co2 = uinp.emissions['i_ef_diesel_co2']  # Scope 1 Emission Factor CO2-e / L
    co2e_ef_diesel_ch4 = uinp.emissions['i_ef_diesel_ch4']  # Scope 1 Emission Factor CO2-e / L
    co2e_ef_diesel_n2o = uinp.emissions['i_ef_diesel_n2o']  # Scope 1 Emission Factor CO2-e / L

    ##co2e from co2
    co2_fuel_co2e = diesel_used * co2e_ef_diesel_co2

    ##co2e from ch4
    ch4_fuel_co2e = diesel_used * co2e_ef_diesel_ch4

    ##co2e from n2o
    n2o_fuel_co2e = diesel_used * co2e_ef_diesel_n2o

    return co2_fuel_co2e, ch4_fuel_co2e, n2o_fuel_co2e


def f_fert_emissions(fert_nitrogen_propn_k_n, fert_propn_urea_k_n, fert_frac_gasf_kn=None):
    '''
    Calculates GHG emissions linked to fertiliser applied to rotation activities, using the methods documented
    in the National Greenhouse Gas Inventory Report.

    Emissions are from several exchanges:

        1. the combined nitrification-denitrification process that occurs on the nitrogen in soil.
        2. atmospheric deposition due to ammonia released from the volatilization of fert which increases
           nitrogen in the nitrogen cycle and therefore increase nitrogen deposition which produces some n2o when interacts with the earth.
        3. runoff and leaching of nitrogen.
        4. urea hydrolysis: Urea applied to the soil reacts with water and the soil enzyme urease and is rapidly
           converted to ammonium and bicarbonate.
        5. Liming hydrolysis: The lime dissolves to form calcium, bicarbonate, and hydroxide ions.


    :param fert_frac_gasf_kn: Fraction of applied fertiliser N volatilised,
        by land use and fertiliser slot. Older workbooks use the uniform factor.
    :return: emissions (kg co2e) per tonne of fert applied.
    '''
    # Use the property rainfall zone for crop fertiliser factors. Older
    # workbooks used the leaching flag for this lookup.
    rainfall_zone = int(pinp.emissions.get('i_fert_rainfall_zone', pinp.emissions['i_leach_factor']))
    ef_fert_crop = uinp.emissions['i_ef_fert_crop_r1'][rainfall_zone]
    ef_atmospheric_dep_fert_crop = uinp.emissions['i_ef_atmospheric_dep_fert_crop_r1'][rainfall_zone]
    ef_fert_pas = uinp.emissions['i_ef_fert_pas']
    ef_atmospheric_dep_fert_pas = uinp.emissions['i_ef_atmospheric_dep_fert_pas']
    n2o_gwp_factor = uinp.emissions['i_n2o_gwp_factor']

    ##nitrogen applied per tonne of each fert
    nitrogen_applied_kn = 1000 * fert_nitrogen_propn_k_n.values

    ##populate the k axis on ef_fert - for some reason ef is different based on whether it is a pasture or a crop
    landuse_is_pas_k = np.isin(sinp.general['i_idx_k'], sinp.general['i_idx_k2'])
    ef_fert_k = np.where(landuse_is_pas_k, ef_fert_pas, ef_fert_crop)
    ef_atmospheric_dep_fert_k = np.where(landuse_is_pas_k, ef_atmospheric_dep_fert_pas, ef_atmospheric_dep_fert_crop)

    ##nitrification
    Cg = uinp.emissions['i_cf_n2o']  # 44/28 - weight conversion factor of Nitrogen (molecular weight 28) to Nitrous oxide (molecular weight 44)
    n2o_fert_kn = nitrogen_applied_kn * ef_fert_k[:,None] * Cg

    ##leaching and runoff
    FracWET = uinp.emissions['i_FracWET_fert'] #fraction of N available for leaching and runoff
    FracLEACH = uinp.emissions['i_FracLEACH_fert'] #fraction of N lost through leaching and runoff
    n2o_leach_kn = f_n2o_leach_runoff(nitrogen_applied_kn, FracWET, FracLEACH)

    ##indirect N2O from atmospheric deposition of volatilised fertiliser N
    if fert_frac_gasf_kn is None:
        fert_frac_gasf_kn = uinp.emissions['i_FracGASM_fert']
    n2o_atmospheric_deposition_kn = f_n2o_atmospheric_deposition(
        nitrogen_applied_kn, ef_atmospheric_dep_fert_k[:, None], fert_frac_gasf_kn
    )

    ##urea hydrolysis
    Cg_co2 = uinp.emissions['i_cf_co2']  # 44/12 - weight conversion factor of carbon (molecular weight 12) to carbon dioxide (molecular weight 44)
    ef_urea = uinp.emissions['i_ef_urea']
    fert_propn_urea_kn = fert_propn_urea_k_n.values
    urea_applied_kn = nitrogen_applied_kn * fert_propn_urea_kn / 0.46
    co2_urea_application_kn = urea_applied_kn * ef_urea * Cg_co2

    ##lime hydrolysis
    ef_limestone = uinp.emissions['i_ef_limestone']
    ef_dolomite = uinp.emissions['i_ef_dolomite']
    FracLime = uinp.emissions['i_FracLime']
    purity_limestone = uinp.emissions['i_purity_limestone']
    purity_dolomite = uinp.emissions['i_purity_dolomite']
    lime_applied_n = 1000 * (fert_nitrogen_propn_k_n.columns == "lime").astype(int)
    co2_lime_application_n = ((lime_applied_n * FracLime * purity_limestone * ef_limestone)
                            + (lime_applied_n * (1-FracLime) * purity_dolomite * ef_dolomite)) * Cg_co2

    ##total co2e
    co2e_fert_kn = ((n2o_fert_kn + n2o_leach_kn + n2o_atmospheric_deposition_kn) * n2o_gwp_factor
                   + co2_urea_application_kn + co2_lime_application_n)

    return co2e_fert_kn

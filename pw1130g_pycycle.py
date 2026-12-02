# pw1130g_pycycle.py
#
# An adaptation of the high-bypass-ratio turbofan example from NASA/OpenMDAO's pyCycle library,
# modified to match the properties on the PW1130G-JM data card (BPR 11.6, OPR 38.1, rated thrust 147.3 kN).
# It is run at the PS cruise thrusts and the four ICAO LTO points to get the combustor inlet conditions
# (P3, T3), which feed the P3T3 method for cruise NOx emissions indices.
#
# Credit: adapted from pyCycle example_cycles/high_bypass_turbofan.py (OpenMDAO / NASA Glenn, Apache 2.0),
# https://github.com/OpenMDAO/pyCycle/blob/ee7e161/example_cycles/high_bypass_turbofan.py
# Changes from the original example are marked "# PW1130G:".

import sys

import numpy as np

import openmdao.api as om

import pycycle.api as pyc


class HBTF(pyc.Cycle):

    def initialize(self):
        # Initialize the model here by setting option variables such as a switch for design vs off-des cases
        self.options.declare('throttle_mode', default='T4', values=['T4', 'percent_thrust','Fn'])           # PW1130G: Added Fn throttle mode to aim for a certain thrust during tuning 

        super().initialize()


    def setup(self):
        #Setup the problem by including all the relavant components here - comp, burner, turbine etc

        #Create any relavent short hands here:
        design = self.options['design']

        USE_TABULAR = True         # PW1130G: Changed USE_TABULAR to TRUE to use pre-computed Jet-A property tabls for faster running and faster convergence (rather than using CEA)
        if USE_TABULAR:
            self.options['thermo_method'] = 'TABULAR'
            self.options['thermo_data'] = pyc.AIR_JETA_TAB_SPEC
            FUEL_TYPE = 'FAR'
        else:
            self.options['thermo_method'] = 'CEA'
            self.options['thermo_data'] = pyc.species_data.janaf
            FUEL_TYPE = 'Jet-A(g)'


        #Add subsystems to build the engine deck:
        self.add_subsystem('fc', pyc.FlightConditions())
        self.add_subsystem('inlet', pyc.Inlet())

        # Note variable promotion for the fan --
        # the LP spool speed and the fan speed are INPUTS that are promoted:
        # Note here that promotion aliases are used. Here Nmech is being aliased to LP_Nmech
        # check out: https://openmdao.org/newdocs/versions/latest/features/core_features/working_with_groups/add_subsystem.html?highlight=alias
        self.add_subsystem('fan', pyc.Compressor(map_data=pyc.FanMap,
                                        bleed_names=[], map_extrap=True), promotes_inputs=[('Nmech','LP_Nmech')])
        self.add_subsystem('splitter', pyc.Splitter())
        self.add_subsystem('duct4', pyc.Duct())
        self.add_subsystem('lpc', pyc.Compressor(map_data=pyc.LPCMap,
                                        map_extrap=True),promotes_inputs=[('Nmech','LP_Nmech')])
        self.add_subsystem('duct6', pyc.Duct())
        self.add_subsystem('hpc', pyc.Compressor(map_data=pyc.HPCMap,
                                        bleed_names=['cool1','cool2','cust'], map_extrap=True),promotes_inputs=[('Nmech','HP_Nmech')])
        self.add_subsystem('bld3', pyc.BleedOut(bleed_names=['cool3','cool4']))
        self.add_subsystem('burner', pyc.Combustor(fuel_type=FUEL_TYPE))
        self.add_subsystem('hpt', pyc.Turbine(map_data=pyc.HPTMap,
                                        bleed_names=['cool3','cool4'], map_extrap=True),promotes_inputs=[('Nmech','HP_Nmech')])
        self.add_subsystem('duct11', pyc.Duct())
        self.add_subsystem('lpt', pyc.Turbine(map_data=pyc.LPTMap,
                                        bleed_names=['cool1','cool2'], map_extrap=True),promotes_inputs=[('Nmech','LP_Nmech')])
        self.add_subsystem('duct13', pyc.Duct())
        self.add_subsystem('core_nozz', pyc.Nozzle(nozzType='CV', lossCoef='Cv'))

        self.add_subsystem('byp_bld', pyc.BleedOut(bleed_names=['bypBld']))
        self.add_subsystem('duct15', pyc.Duct())
        self.add_subsystem('byp_nozz', pyc.Nozzle(nozzType='CV', lossCoef='Cv'))

        #Create shaft instances. Note that LP shaft has 3 ports! => no gearbox
        self.add_subsystem('lp_shaft', pyc.Shaft(num_ports=3),promotes_inputs=[('Nmech','LP_Nmech')])
        self.add_subsystem('hp_shaft', pyc.Shaft(num_ports=2),promotes_inputs=[('Nmech','HP_Nmech')])
        self.add_subsystem('perf', pyc.Performance(num_nozzles=2, num_burners=1))

        # Now use the explicit connect method to make connections -- connect(<from>, <to>)

        #Connect the inputs to perf group
        self.connect('inlet.Fl_O:tot:P', 'perf.Pt2')
        self.connect('hpc.Fl_O:tot:P', 'perf.Pt3')
        self.connect('burner.Wfuel', 'perf.Wfuel_0')
        self.connect('inlet.F_ram', 'perf.ram_drag')
        self.connect('core_nozz.Fg', 'perf.Fg_0')
        self.connect('byp_nozz.Fg', 'perf.Fg_1')

        #LP-shaft connections
        self.connect('fan.trq', 'lp_shaft.trq_0')
        self.connect('lpc.trq', 'lp_shaft.trq_1')
        self.connect('lpt.trq', 'lp_shaft.trq_2')
        #HP-shaft connections
        self.connect('hpc.trq', 'hp_shaft.trq_0')
        self.connect('hpt.trq', 'hp_shaft.trq_1')
        #Ideally expanding flow by conneting flight condition static pressure to nozzle exhaust pressure
        self.connect('fc.Fl_O:stat:P', 'core_nozz.Ps_exhaust')
        self.connect('fc.Fl_O:stat:P', 'byp_nozz.Ps_exhaust')

        #Create a balance component
        # Balances can be a bit confusing, here's some explanation -
        #   State Variables:
        #           (W)        Inlet mass flow rate to implictly balance thrust
        #                      LHS: perf.Fn  == RHS: Thrust requirement (set when TF is instantiated)
        #
        #           (FAR)      Fuel-air ratio to balance Tt4
        #                      LHS: burner.Fl_O:tot:T  == RHS: Tt4 target (set when TF is instantiated)
        #
        #           (lpt_PR)   LPT press ratio to balance shaft power on the low spool
        #           (hpt_PR)   HPT press ratio to balance shaft power on the high spool
        # Ref: look at the XDSM diagrams in the pyCycle paper and this:
        # http://openmdao.org/newdocs/versions/latest/features/building_blocks/components/balance_comp.html

        balance = self.add_subsystem('balance', om.BalanceComp())
        if design:
            balance.add_balance('W', units='lbm/s', eq_units='lbf')
            #Here balance.W is implicit state variable that is the OUTPUT of balance object
            self.connect('balance.W', 'fc.W') #Connect the output of balance to the relevant input
            self.connect('perf.Fn', 'balance.lhs:W')       #This statement makes perf.Fn the LHS of the balance eqn.
            self.promotes('balance', inputs=[('rhs:W', 'Fn_DES')])

            balance.add_balance('FAR', eq_units='degR', lower=1e-4, val=.017)
            self.connect('balance.FAR', 'burner.Fl_I:FAR')
            self.connect('burner.Fl_O:tot:T', 'balance.lhs:FAR')
            self.promotes('balance', inputs=[('rhs:FAR', 'T4_MAX')])

            # Note that for the following two balances the mult val is set to -1 so that the NET torque is zero
            balance.add_balance('lpt_PR', val=1.5, lower=1.001, upper=8,
                                eq_units='hp', use_mult=True, mult_val=-1)
            self.connect('balance.lpt_PR', 'lpt.PR')
            self.connect('lp_shaft.pwr_in_real', 'balance.lhs:lpt_PR')
            self.connect('lp_shaft.pwr_out_real', 'balance.rhs:lpt_PR')

            balance.add_balance('hpt_PR', val=1.5, lower=1.001, upper=8,
                                eq_units='hp', use_mult=True, mult_val=-1)
            self.connect('balance.hpt_PR', 'hpt.PR')
            self.connect('hp_shaft.pwr_in_real', 'balance.lhs:hpt_PR')
            self.connect('hp_shaft.pwr_out_real', 'balance.rhs:hpt_PR')

        else:

            #In OFF-DESIGN mode we need to redefine the balances:
            #   State Variables:
            #           (W)        Inlet mass flow rate to balance core flow area
            #                      LHS: core_nozz.Throat:stat:area == Area from DESIGN calculation
            #
            #           (FAR)      Fuel-air ratio to balance Thrust req.
            #                      LHS: perf.Fn  == RHS: Thrust requirement (set when TF is instantiated)
            #
            #           (BPR)      Bypass ratio to balance byp. noz. area
            #                      LHS: byp_nozz.Throat:stat:area == Area from DESIGN calculation
            #
            #           (lp_Nmech)   LP spool speed to balance shaft power on the low spool
            #           (hp_Nmech)   HP spool speed to balance shaft power on the high spool

            if self.options['throttle_mode'] == 'T4':
                balance.add_balance('FAR', val=0.017, lower=1e-4, eq_units='degR')
                self.connect('balance.FAR', 'burner.Fl_I:FAR')
                self.connect('burner.Fl_O:tot:T', 'balance.lhs:FAR')
                self.promotes('balance', inputs=[('rhs:FAR', 'T4_MAX')])

            elif self.options['throttle_mode'] == 'Fn':           # PW1130G: 'Fn' mode - vary fuel-air ratio until perf.Fn equals Fn_target
                balance.add_balance('FAR', val=0.017, lower=1e-4, eq_units='lbf')
                self.connect('balance.FAR', 'burner.Fl_I:FAR')
                self.connect('perf.Fn', 'balance.lhs:FAR')
                self.promotes('balance', inputs=[('rhs:FAR', 'Fn_target')])


            balance.add_balance('W', units='lbm/s', lower=10., upper=3000., eq_units='inch**2') # PW1130G: Changed upper limit from 1000lbm/s to 3000lbm/s to better represent the engine with throttle 147 kN aand BPR 11.6 engine is capable of
            self.connect('balance.W', 'fc.W')
            self.connect('core_nozz.Throat:stat:area', 'balance.lhs:W')

            balance.add_balance('BPR', lower=2., upper=25., eq_units='inch**2') # PW1130G: Changed upper limit from 10 to 25 to better represent the engine with throttle 147 kN aand BPR 11.6 engine is capable of. Note that PW1130G BPR is 11.6, however changes with part power.
            self.connect('balance.BPR', 'splitter.BPR')
            self.connect('byp_nozz.Throat:stat:area', 'balance.lhs:BPR')

            # Again for the following two balances the mult val is set to -1 so that the NET torque is zero
            balance.add_balance('lp_Nmech', val=1.5, units='rpm', lower=500., eq_units='hp', use_mult=True, mult_val=-1)
            self.connect('balance.lp_Nmech', 'LP_Nmech')
            self.connect('lp_shaft.pwr_in_real', 'balance.lhs:lp_Nmech')
            self.connect('lp_shaft.pwr_out_real', 'balance.rhs:lp_Nmech')

            balance.add_balance('hp_Nmech', val=1.5, units='rpm', lower=500., eq_units='hp', use_mult=True, mult_val=-1)
            self.connect('balance.hp_Nmech', 'HP_Nmech')
            self.connect('hp_shaft.pwr_in_real', 'balance.lhs:hp_Nmech')
            self.connect('hp_shaft.pwr_out_real', 'balance.rhs:hp_Nmech')

            # Specify the order in which the subsystems are executed:

            # self.set_order(['balance', 'fc', 'inlet', 'fan', 'splitter', 'duct4', 'lpc', 'duct6', 'hpc', 'bld3', 'burner', 'hpt', 'duct11',
            #                 'lpt', 'duct13', 'core_nozz', 'byp_bld', 'duct15', 'byp_nozz', 'lp_shaft', 'hp_shaft', 'perf'])

        # Set up all the flow connections:
        self.pyc_connect_flow('fc.Fl_O', 'inlet.Fl_I')
        self.pyc_connect_flow('inlet.Fl_O', 'fan.Fl_I')
        self.pyc_connect_flow('fan.Fl_O', 'splitter.Fl_I')
        self.pyc_connect_flow('splitter.Fl_O1', 'duct4.Fl_I')
        self.pyc_connect_flow('duct4.Fl_O', 'lpc.Fl_I')
        self.pyc_connect_flow('lpc.Fl_O', 'duct6.Fl_I')
        self.pyc_connect_flow('duct6.Fl_O', 'hpc.Fl_I')
        self.pyc_connect_flow('hpc.Fl_O', 'bld3.Fl_I')
        self.pyc_connect_flow('bld3.Fl_O', 'burner.Fl_I')
        self.pyc_connect_flow('burner.Fl_O', 'hpt.Fl_I')
        self.pyc_connect_flow('hpt.Fl_O', 'duct11.Fl_I')
        self.pyc_connect_flow('duct11.Fl_O', 'lpt.Fl_I')
        self.pyc_connect_flow('lpt.Fl_O', 'duct13.Fl_I')
        self.pyc_connect_flow('duct13.Fl_O','core_nozz.Fl_I')
        self.pyc_connect_flow('splitter.Fl_O2', 'byp_bld.Fl_I')
        self.pyc_connect_flow('byp_bld.Fl_O', 'duct15.Fl_I')
        self.pyc_connect_flow('duct15.Fl_O', 'byp_nozz.Fl_I')

        #Bleed flows:
        self.pyc_connect_flow('hpc.cool1', 'lpt.cool1', connect_stat=False)
        self.pyc_connect_flow('hpc.cool2', 'lpt.cool2', connect_stat=False)
        self.pyc_connect_flow('bld3.cool3', 'hpt.cool3', connect_stat=False)
        self.pyc_connect_flow('bld3.cool4', 'hpt.cool4', connect_stat=False)

        #Specify solver settings:
        newton = self.nonlinear_solver = om.NewtonSolver()
        newton.options['atol'] = 1e-8

        # set this very small, so it never activates and we rely on atol
        newton.options['rtol'] = 1e-99
        newton.options['iprint'] = 2
        newton.options['maxiter'] = 50
        newton.options['solve_subsystems'] = True
        newton.options['max_sub_solves'] = 1000
        newton.options['reraise_child_analysiserror'] = False
        # ls = newton.linesearch = BoundsEnforceLS()
        ls = newton.linesearch = om.ArmijoGoldsteinLS()
        ls.options['maxiter'] = 3
        ls.options['rho'] = 0.75
        # ls.options['print_bound_enforce'] = True

        self.linear_solver = om.DirectSolver()

        super().setup()


def viewer(prob, pt, file=sys.stdout):
    """
    print a report of all the relevant cycle properties
    """

    if pt == 'DESIGN':
        MN = prob['DESIGN.fc.Fl_O:stat:MN']
        LPT_PR = prob['DESIGN.balance.lpt_PR']
        HPT_PR = prob['DESIGN.balance.hpt_PR']
        FAR = prob['DESIGN.balance.FAR']
    else:
        MN = prob[pt+'.fc.Fl_O:stat:MN']
        LPT_PR = prob[pt+'.lpt.PR']
        HPT_PR = prob[pt+'.hpt.PR']
        FAR = prob[pt+'.balance.FAR']

    summary_data = (MN[0], prob[pt+'.fc.alt'][0], prob[pt+'.inlet.Fl_O:stat:W'][0], prob[pt+'.perf.Fn'][0],
                        prob[pt+'.perf.Fg'][0], prob[pt+'.inlet.F_ram'][0], prob[pt+'.perf.OPR'][0],
                        prob[pt+'.perf.TSFC'][0], prob[pt+'.splitter.BPR'][0])

    print(file=file, flush=True)
    print(file=file, flush=True)
    print(file=file, flush=True)
    print("----------------------------------------------------------------------------", file=file, flush=True)
    print("                              POINT:", pt, file=file, flush=True)
    print("----------------------------------------------------------------------------", file=file, flush=True)
    print("                       PERFORMANCE CHARACTERISTICS", file=file, flush=True)
    print("    Mach      Alt       W      Fn      Fg    Fram     OPR     TSFC      BPR ", file=file, flush=True)
    print(" %7.5f  %7.1f %7.3f %7.1f %7.1f %7.1f %7.3f  %7.5f  %7.3f" %summary_data, file=file, flush=True)


    fs_names = ['fc.Fl_O', 'inlet.Fl_O', 'fan.Fl_O', 'splitter.Fl_O1', 'splitter.Fl_O2',
                'duct4.Fl_O', 'lpc.Fl_O', 'duct6.Fl_O', 'hpc.Fl_O', 'bld3.Fl_O', 'burner.Fl_O',
                'hpt.Fl_O', 'duct11.Fl_O', 'lpt.Fl_O', 'duct13.Fl_O', 'core_nozz.Fl_O', 'byp_bld.Fl_O',
                'duct15.Fl_O', 'byp_nozz.Fl_O']
    fs_full_names = [f'{pt}.{fs}' for fs in fs_names]
    pyc.print_flow_station(prob, fs_full_names, file=file)

    comp_names = ['fan', 'lpc', 'hpc']
    comp_full_names = [f'{pt}.{c}' for c in comp_names]
    pyc.print_compressor(prob, comp_full_names, file=file)

    pyc.print_burner(prob, [f'{pt}.burner'], file=file)

    turb_names = ['hpt', 'lpt']
    turb_full_names = [f'{pt}.{t}' for t in turb_names]
    pyc.print_turbine(prob, turb_full_names, file=file)

    noz_names = ['core_nozz', 'byp_nozz']
    noz_full_names = [f'{pt}.{n}' for n in noz_names]
    pyc.print_nozzle(prob, noz_full_names, file=file)

    shaft_names = ['hp_shaft', 'lp_shaft']
    shaft_full_names = [f'{pt}.{s}' for s in shaft_names]
    pyc.print_shaft(prob, shaft_full_names, file=file)

    bleed_names = ['hpc', 'bld3', 'byp_bld']
    bleed_full_names = [f'{pt}.{b}' for b in bleed_names]
    pyc.print_bleed(prob, bleed_full_names, file=file)


class MP_PW1130G(pyc.MPCycle):     # PW1130G: renamed class from MPhbtf

    def setup(self):

        self.pyc_add_pnt('DESIGN', HBTF(thermo_method='CEA')) # Create an instace of the High Bypass ratio Turbofan

        self.set_input_defaults('DESIGN.inlet.MN', 0.751)
        self.set_input_defaults('DESIGN.fan.MN', 0.4578)
        self.set_input_defaults('DESIGN.splitter.BPR', 11.6)     # Changed design BPR to that of the engines: 11.6 (from 5.105)
        self.set_input_defaults('DESIGN.splitter.MN1', 0.3104)
        self.set_input_defaults('DESIGN.splitter.MN2', 0.4518)
        self.set_input_defaults('DESIGN.duct4.MN', 0.3121)
        self.set_input_defaults('DESIGN.lpc.MN', 0.3059)
        self.set_input_defaults('DESIGN.duct6.MN', 0.3563)
        self.set_input_defaults('DESIGN.hpc.MN', 0.2442)
        self.set_input_defaults('DESIGN.bld3.MN', 0.3000)
        self.set_input_defaults('DESIGN.burner.MN', 0.1025)
        self.set_input_defaults('DESIGN.hpt.MN', 0.3650)
        self.set_input_defaults('DESIGN.duct11.MN', 0.3063)
        self.set_input_defaults('DESIGN.lpt.MN', 0.4127)
        self.set_input_defaults('DESIGN.duct13.MN', 0.4463)
        self.set_input_defaults('DESIGN.byp_bld.MN', 0.4489)
        self.set_input_defaults('DESIGN.duct15.MN', 0.4589)
        self.set_input_defaults('DESIGN.LP_Nmech', 4666.1, units='rpm')
        self.set_input_defaults('DESIGN.HP_Nmech', 14705.7, units='rpm')

        # --- Set up bleed values -----

        self.pyc_add_cycle_param('inlet.ram_recovery', 0.9990)
        self.pyc_add_cycle_param('duct4.dPqP', 0.0048)
        self.pyc_add_cycle_param('duct6.dPqP', 0.0101)
        self.pyc_add_cycle_param('burner.dPqP', 0.0540)
        self.pyc_add_cycle_param('duct11.dPqP', 0.0051)
        self.pyc_add_cycle_param('duct13.dPqP', 0.0107)
        self.pyc_add_cycle_param('duct15.dPqP', 0.0149)
        self.pyc_add_cycle_param('core_nozz.Cv', 0.9933)
        self.pyc_add_cycle_param('byp_bld.bypBld:frac_W', 0.005)
        self.pyc_add_cycle_param('byp_nozz.Cv', 0.9939)
        self.pyc_add_cycle_param('hpc.cool1:frac_W', 0.050708)
        self.pyc_add_cycle_param('hpc.cool1:frac_P', 0.5)
        self.pyc_add_cycle_param('hpc.cool1:frac_work', 0.5)
        self.pyc_add_cycle_param('hpc.cool2:frac_W', 0.020274)
        self.pyc_add_cycle_param('hpc.cool2:frac_P', 0.55)
        self.pyc_add_cycle_param('hpc.cool2:frac_work', 0.5)
        self.pyc_add_cycle_param('bld3.cool3:frac_W', 0.067214)
        self.pyc_add_cycle_param('bld3.cool4:frac_W', 0.101256)
        self.pyc_add_cycle_param('hpc.cust:frac_P', 0.5)
        self.pyc_add_cycle_param('hpc.cust:frac_work', 0.5)
        self.pyc_add_cycle_param('hpc.cust:frac_W', 0.0445)
        self.pyc_add_cycle_param('hpt.cool3:frac_P', 1.0)
        self.pyc_add_cycle_param('hpt.cool4:frac_P', 0.0)
        self.pyc_add_cycle_param('lpt.cool1:frac_P', 1.0)
        self.pyc_add_cycle_param('lpt.cool2:frac_P', 0.0)
        self.pyc_add_cycle_param('hp_shaft.HPX', 250.0, units='hp')

        #self.od_pts = ['OD_full_pwr', 'OD_part_pwr']      # PW1130G: Commented out since won't be used.

        #self.od_MNs = [0.8, 0.8]      # PW1130G: Commented out since won't be used.
        #self.od_alts = [35000.0, 35000.0]      # PW1130G: Commented out since won't be used.
        #self.od_Fn_target = [5500.0, 5300]      # PW1130G: Commented out since won't be used.
        #self.od_dTs = [0.0, 0.0]      # PW1130G: Commented out since won't be used.

                # PW1130G: off-design points replace the example's OD_full_pwr / OD_part_pwr
        # CR  = cruise (36,000 ft, M0.78) at the PS thrusts -> cruise P3, T3
        # SLS = sea-level static at the ICAO LTO thrusts (7/30/85/100% of 147.3 kN) -> ground P3, T3 paired with EEDB NOx EIs
        self.pyc_add_pnt('CR', HBTF(design=False, thermo_method='CEA', throttle_mode='Fn'))

        self.set_input_defaults('CR.fc.MN', 0.78)
        self.set_input_defaults('CR.fc.alt', 36000., units='ft')
        self.set_input_defaults('CR.fc.dTs', 0., units='degR')

        self.pyc_add_pnt('SLS', HBTF(design=False, thermo_method='CEA', throttle_mode='Fn'))

        # PW1130G: SLS starts at cruise conditions; the run script walks it down to sea level in steps
        self.set_input_defaults('SLS.fc.MN', 0.78)
        self.set_input_defaults('SLS.fc.alt', 36000., units='ft')
        self.set_input_defaults('SLS.fc.dTs', 0., units='degR')

        self.pyc_use_default_des_od_conns()

        #Set up the RHS of the balances!
        self.pyc_connect_des_od('core_nozz.Throat:stat:area','balance.rhs:W')
        self.pyc_connect_des_od('byp_nozz.Throat:stat:area','balance.rhs:BPR')

        super().setup()


if __name__ == "__main__":

    import time

    # PW1130G: single test run replacing the example's flight-envelope loop; prints the values needed for P3T3
    prob = om.Problem()
    prob.model = MP_PW1130G()          # use MPhbtf() if you didn't rename the class
    prob.setup()

    # PW1130G: design point = top-of-climb-style condition at the mission cruise altitude/Mach;
    # Fn_DES 24 kN is above the PS start-of-cruise thrust (21.3 kN), so all of cruise is part power
    prob.set_val('DESIGN.fc.alt', 36000., units='ft')
    prob.set_val('DESIGN.fc.MN', 0.78)
    prob.set_val('DESIGN.Fn_DES', 24.0, units='kN')
    prob.set_val('DESIGN.T4_MAX', 3100., units='degR')   # PW1130G: 1722 K; calibrated so ICAO fuel flows match EEDB within ~10%

    # PW1130G: fan x LPC x HPC = 1.45 x 2.4 x 10.95 = 38.1 (data card OPR); low fan PR typical of a geared high-BPR fan
    prob.set_val('DESIGN.fan.PR', 1.45)
    prob.set_val('DESIGN.lpc.PR', 2.4)
    prob.set_val('DESIGN.hpc.PR', 10.95)

    # PW1130G: efficiencies raised from the example's 2000s-era values to modern GTF levels (calibration)
    prob.set_val('DESIGN.fan.eff', 0.93)
    prob.set_val('DESIGN.lpc.eff', 0.92)
    prob.set_val('DESIGN.hpc.eff', 0.89)
    prob.set_val('DESIGN.hpt.eff', 0.91)
    prob.set_val('DESIGN.lpt.eff', 0.93)

    # PW1130G: initial guesses - lpt_PR raised from 4 to 8 because the LPT must drive a BPR 11.6 fan;
    # W and BPR guesses sized for the PW1130G
    prob['DESIGN.balance.FAR'] = 0.025
    prob['DESIGN.balance.W'] = 300.
    prob['DESIGN.balance.lpt_PR'] = 8.0
    prob['DESIGN.balance.hpt_PR'] = 4.0
    prob['DESIGN.fc.balance.Pt'] = 5.2
    prob['DESIGN.fc.balance.Tt'] = 440.0

    for pt in ['CR', 'SLS']:
        prob[pt+'.balance.FAR'] = 0.02
        prob[pt+'.balance.W'] = 300.
        prob[pt+'.balance.BPR'] = 11.6
        prob[pt+'.balance.lp_Nmech'] = 4666.
        prob[pt+'.balance.hp_Nmech'] = 14705.
        prob[pt+'.hpt.PR'] = 4.
        prob[pt+'.lpt.PR'] = 8.
        prob[pt+'.fan.map.RlineMap'] = 2.0
        prob[pt+'.lpc.map.RlineMap'] = 2.0
        prob[pt+'.hpc.map.RlineMap'] = 2.0
        prob.set_val(pt+'.Fn_target', 21.3, units='kN')   # PS start-of-cruise thrust per engine

    prob.set_solver_print(level=-1)                        # silent; change to level=2, depth=2 if it fails to converge

    st = time.time()
    prob.run_model()
    print(f"Run time: {time.time() - st:.1f} s")

    # PW1130G: print the quantities needed for P3T3 (SI units)
    for pt in ['DESIGN', 'CR']:
        Fn  = prob.get_val(pt+'.perf.Fn', units='kN')[0]
        Wf  = prob.get_val(pt+'.burner.Wfuel', units='kg/s')[0]
        OPR = prob.get_val(pt+'.perf.OPR')[0]
        BPR = prob.get_val(pt+'.splitter.BPR')[0]
        P3  = prob.get_val(pt+'.hpc.Fl_O:tot:P', units='kPa')[0]
        T3  = prob.get_val(pt+'.hpc.Fl_O:tot:T', units='K')[0]
        print(f"{pt:7s} Fn = {Fn:6.2f} kN   Wf = {Wf:.4f} kg/s   OPR = {OPR:5.2f}   BPR = {BPR:5.2f}   "
              f"P3 = {P3:6.0f} kPa   T3 = {T3:5.1f} K")

    # PW1130G: Step 2a - walk SLS point from cruise to sea-level static (continuation)
    walk = [(36000., 0.78, 21.3), (25000., 0.60, 34.1), (15000., 0.45, 53.3),
            (5000., 0.30, 74.6), (0., 0.15, 89.5), (0., 0.001, 95.9)]   # (alt ft, Mach, Fn kN)
    for alt, MN, Fn in walk:
        prob.set_val('SLS.fc.alt', alt, units='ft')
        prob.set_val('SLS.fc.MN', MN)
        prob.set_val('SLS.Fn_target', Fn, units='kN')
        prob.run_model()

    # PW1130G: Step 2b - ICAO LTO points, stored in data-card order [T/O, C/O, App, Idle]
    F00 = 147.3
    LTO_frac = np.array([1.00, 0.85, 0.30, 0.07])
    P3_LTO, T3_LTO, Wf_LTO = np.zeros(4), np.zeros(4), np.zeros(4)
    for i in [1, 0, 2, 3]:                                              # run order 85, 100, 30, 7 %
        prob.set_val('SLS.Fn_target', LTO_frac[i] * F00, units='kN')
        prob.run_model()
        P3_LTO[i] = prob.get_val('SLS.hpc.Fl_O:tot:P', units='kPa')[0]
        T3_LTO[i] = prob.get_val('SLS.hpc.Fl_O:tot:T', units='K')[0]
        Wf_LTO[i] = prob.get_val('SLS.burner.Wfuel', units='kg/s')[0]

    # PW1130G: Step 2c - cruise sweep over PS thrust range
    Fn_CR = np.linspace(21.5, 17.5, 6)
    P3_CR, T3_CR, Wf_CR = np.zeros(6), np.zeros(6), np.zeros(6)
    for k, Fn in enumerate(Fn_CR):
        prob.set_val('CR.Fn_target', Fn, units='kN')
        prob.run_model()
        P3_CR[k] = prob.get_val('CR.hpc.Fl_O:tot:P', units='kPa')[0]
        T3_CR[k] = prob.get_val('CR.hpc.Fl_O:tot:T', units='K')[0]
        Wf_CR[k] = prob.get_val('CR.burner.Wfuel', units='kg/s')[0]

    print("LTO  P3 [kPa]:", P3_LTO.round(0), " T3 [K]:", T3_LTO.round(1), " Wf/EEDB:", (Wf_LTO / np.array([1.023, 0.839, 0.279, 0.099])).round(3))
    print("CR   Fn [kN]:", Fn_CR, " P3 [kPa]:", P3_CR.round(0), " T3 [K]:", T3_CR.round(1), " Wf [kg/s]:", Wf_CR.round(4))
    print(f"Total run time: {time.time() - st:.1f} s")
    
    # Full station-by-station report (optional, written to a text file)
    with open('pw1130g_view.out', 'w') as f:
        viewer(prob, 'DESIGN', file=f)
        viewer(prob, 'CR', file=f)

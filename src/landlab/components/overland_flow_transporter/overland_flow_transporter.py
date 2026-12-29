"""Landlab component for calculating shallow overland flow
sediment transport using Govers' equation (1992)
"""

from landlab import Component
from landlab.components import FlowAccumulator
import numpy as np

try:  # optional speed-up: compile the node loop when numba is available
    from numba import njit
except ImportError:  # pragma: no cover
    njit = None


def _route_road_py(stack, rec, is_ditch, is_exit, q, Maf, E, D, M_c, dt, infl, outf):
    """Route road sediment through the flow network, upstream node first.

    Fills `outf` (outgoing flux per node) and accumulates `infl` (incoming
    flux per node) in place. Ditch nodes are skipped. A node passes on what
    arrives from upstream plus what it releases itself (at most its stored fines
    and at most `D`), up to its transport capacity.

    The capacity is `E * A_f`, with A_f = min(1, M_af / M_c) the areal fraction of
    fines at the surface. A_f is taken at the end of the step, when the node holds
    M_af = Maf + dt*(infl - out). Solving out = E*M_af/M_c for `out` gives the
    expression below. (With A_f from the start of the step, a bare node would block
    all sediment from upstream for a whole step, and results would depend strongly
    on dt.) Where `M_c` is 0 the capacity is `E`.
    """
    for k in range(stack.size):
        n = stack[k]
        if is_ditch[n]:
            continue
        r = rec[n]
        if q[n] > 0 and (r != n or is_exit[n]):
            avail = max(min(Maf[n]/dt, D[n]) + infl[n], 0.0)
            cap = E[n]
            if M_c[n] > 0:
                cap *= min(1.0, max(Maf[n] + dt*infl[n], 0.0)/(M_c[n] + dt*E[n]))
            out = min(cap, avail)
            outf[n] = out
            if r != n:
                infl[r] += out


# Same function compiled by numba if available (identical results, much faster).
_route_road = njit(cache=True)(_route_road_py) if njit is not None else _route_road_py


class OverlandFlowTransporter(Component):
    """Erodes a surface with shallow overland flow using physics-based formulations 
    for entrainment and transport that can directly use sediment size distribution 
    and surface roughness. The sediment transport rate is calculated using Govers' 
    equation (1992) with shear stress partitioning.

    References:
    ----------
    Govers, G. (1992). Evaluation of transporting capacity formulae for overland 
    flow. In Overland Flow: Hydraulics and Erosion Mechanics (pp. 243–273). New 
    York: Chapman and Hall.
    """

    _name = "OverlandFlowTransporter"

    _unit_agnostic = False

    _info = {
        "sediment__mass_influx": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg/time",
            "mapping": "node",
            "doc": "Mass incoming streamwise sediment transport rate",
        },
        "sediment__mass_outflux": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg/time",
            "mapping": "node",
            "doc": "Mass outgoing streamwise sediment transport rate",
        },
        "flow__upstream_node_order": {
            "dtype": int,
            "intent": "in",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "Node array containing downstream-to-upstream ordered list of node IDs",
        },
        "flow__receiver_node": {
            "dtype": int,
            "intent": "in",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "Node array of receivers (node that receives flow from current node)",
        },
        "surface_water__discharge": {
            "dtype": float,
            "intent": "in",
            "optional": False,
            "units": "m**3/time",
            "mapping": "node",
            "doc": "Volumetric discharge of surface water",
        },
        "topographic__elevation": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "Land surface topographic elevation",
        },
        "topographic__steepest_slope": {
            "dtype": float,
            "intent": "in",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "The steepest *downhill* slope",
        },
        "active__depth": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "Depth of active layer of sediment of the road cross\
                section",
        },
        "active__depth_fines": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "Depth of fine sediment in the active layer",
        },
        "active__depth_coarse": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "Depth of coarse sediment in the active layer",
        },
        "active__mass": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "Mass of active layer of sediment of the road cross\
                section",
        },
        "active__mass_fines": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "Mass of fine sediment in the active layer",
        },
        "active__mass_coarse": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "Mass of coarse sediment in the active layer",
        },
        "total__roughness": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "Total Manning's roughness",
        },
        "shear_stress__partitioning": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "Shear stress partitioning ratio",
        },
        "shear__stress": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "Pa",
            "mapping": "node",
            "doc": "Shear stress at node",
        },

    }

    def __init__(
        self,
        grid,
        n_c=0.05,
        n_f=0.015,
        n_f_ditch=0.05,
        n_t_ditch=0.6,
        rho_w=1000,
        rho_s=2650,
        g=9.81,
        d50=2e-4,
        d50_ditch=0.001,
        tau_c=0.178,
        tau_c_ditch=0.567,
        porosity_f = 0.35,
        porosity_c = 0.35,
        longitudinal_slope = 0.125,
        d95=0.019,
        row=15,
        ditch_treatment=None,
        flow_accumulator=None,
        depression_finder=None,
        reuse_hydrology=True,
        dt_init=1000,
        slope_floor=0.5,
        integrator="rk4",
        min_slope=1e-3,
        k_detach=None,
        fines_exposure=True,
    ):
        """Initialize OverlandFlowTransporter.
        
        Parameters
        ----------
        grid : ModelGrid
            Landlab ModelGrid object
        n_c : float
            The Manning's roughness of the surface's coarse material
        n_f : float
            The Manning's roughness of the surface's fine material
        rho_w : int
            The density of water [kg/m^3]
        rho_s : int
            The density of sediment [kg/m^3]
        g : float
            Acceleration of gravity [m/s^2]
        d50 : float
            The median grain size (d50) of the surface's material [m]
        tau_c : float
            The critical shear stress required to move sediment [Pa]
        d50_ditch : float
            Median grain size of the ditch bed [m]. The ditch transport capacity
            (Govers, with K proportional to d50_ditch**-0.811) is evaluated for this
            bed material, not for the fines delivered from the road. With the
            default 1 mm sand and tau_c_ditch = 0.567 Pa, the ditch is mostly a trap:
            the median ditch shear is far below the threshold, and at least about
            80% of the sediment entering the ditch stays in it. This is a modelling
            choice. Using the road's fines (25 um, 0.071 Pa) instead raised cutslope
            export by 20% in a 5-seed test (13% for 45 um, 0.106 Pa); fillslope and
            lateral inflow did not change.
        tau_c_ditch : float
            The critical shear stress required to move sediment in the ditch [Pa];
            keep it consistent with d50_ditch (see above).
        reuse_hydrology : bool
            If True, route flow on the flooded surface once per RK4 step (stage 1)
            and reuse it for stages 2-4. Faster (flow routing is about 40% of the
            run time), but the flooded surface then ignores the roughness change
            within a step, so results differ slightly (a few percent in the step
            study). Default True.
        dt_init : float
            Largest time step [s] (default 1000). Export changed by about 35% between
            5000 and 1000 s and by about 6% between 1000 and 250 s (reuse_hydrology=True).
        slope_floor : float
            Road shear uses max(flooded slope, slope_floor * longitudinal slope), so
            near-zero water-surface slopes cannot switch erosion off. Default 0.5.
        integrator : {"rk4", "euler"}
            Time stepper for the road fines mass. "rk4" (default) evaluates the
            right-hand side four times per step; "euler" (forward Euler) once, so
            it costs about a quarter as much at the same time step.
        min_slope : float
            Smallest slope used anywhere in the hydraulics [m/m] (default 1e-3): the
            road flow depth, the flooded water-surface slope and the ditch bed
            slope are all clamped to it. Ditch depth scales as slope**(-3/13), so
            a near-zero slope (flat or adverse bed) otherwise gives metre-deep flow.
        k_detach : float or None
            Detachment coefficient of the road surface [s/m]. If given, each road
            node releases its own fines no faster than
            k_detach * (shear stress - tau_c) [kg/m^2/s]; sediment arriving from
            upstream is not limited. None (default) means no limit: a node can
            lose all its fines in one time step if the flow can carry them. The
            ditch is not affected.
        fines_exposure : bool
            If True (default), the road's transport capacity is multiplied by the
            areal fraction of fines exposed at the surface,
            A_f = min(1, M_af / M_c), where M_af is the mass of fines in the active
            layer and M_c is the mass of fines that just fills the pores of the
            coarse material. Capacity then falls to zero as the fines wash out. If
            False, the whole surface is treated as fines (A_f = 1). The ditch is
            not affected.
        """

        super().__init__(grid)
        self._area = grid.dx*grid.dy
        
        # Parameters
        self._n_c = n_c
        self._n_f = n_f
        self._n_t_ditch = n_t_ditch
        self._n_f_ditch = n_f_ditch
        self._rho_w = rho_w
        self._rho_s = rho_s
        self._g = g
        self._d50 = d50
        self._d50_ditch = d50_ditch
        self._tau_c = tau_c
        self._tau_c_ditch = tau_c_ditch
        self._longitudinal_slope = longitudinal_slope
        self._d95 = d95
        self._row = row
        self._fa = flow_accumulator
        self._df = depression_finder
        self._reuse_hydrology = reuse_hydrology
        self._dt_init = dt_init
        self._slope_floor = slope_floor
        if integrator not in ("rk4", "euler"):
            raise ValueError(f"integrator must be 'rk4' or 'euler', got {integrator!r}")
        self._integrator = integrator
        self._min_slope = min_slope
        if k_detach is not None and not k_detach > 0:
            raise ValueError(f"k_detach must be positive or None, got {k_detach!r}")
        self._k_detach = k_detach
        self._fines_exposure = fines_exposure
        self._hyd = None
        self._ditch_treatment = ditch_treatment
        
        # Fields and arrays
        self._topographic_elev = grid.at_node["topographic__elevation"]
        self._discharge = grid.at_node["surface_water__discharge"]
        self._slope = grid.at_node["topographic__steepest_slope"]
        self._node_stack= grid.at_node["flow__upstream_node_order"]
        self._receiver_node = grid.at_node["flow__receiver_node"]
        self._Sa = grid.at_node["active__depth"]
        self._Saf = grid.at_node["active__depth_fines"]
        self._Sac = grid.at_node["active__depth_coarse"]
        self._Ma = grid.at_node["active__mass"]
        self._Maf = grid.at_node["active__mass_fines"]
        self._Mac = grid.at_node["active__mass_coarse"]
        self._road_flag = grid.at_node["flag"]

        if "phi_c_a" in grid.at_node:
            self._phi_c_a = grid.at_node["phi_c_a"]
        else:
            self._phi_c_a = grid.add_ones(
                "phi_c_a", at="node", dtype=float
            )
            self._phi_c_a *= porosity_c
        
        if "phi_f_a" in grid.at_node:
            self._phi_f_a = grid.at_node["phi_f_a"]
        else:
            self._phi_f_a = grid.add_ones(
                "phi_f_a", at="node", dtype=float
            )
            self._phi_f_a *= porosity_f
        
        super().initialize_output_fields()
        self.f_s = grid.at_node["shear_stress__partitioning"]
        self.n_t = grid.at_node["total__roughness"]
        self.shear_stress = grid.at_node["shear__stress"]
        self.sediment_influx = grid.at_node["sediment__mass_influx"]
        self.sediment_outflux = grid.at_node["sediment__mass_outflux"]

        #for ditch grid
        #self.Maf_plot = [self._Maf[self.grid.nodes[self._row, 9:]]/self._Mac[self.grid.nodes[self._row, 9:]]]
        self.Maf_plot = [self._Maf[self.grid.nodes[self._row, :]]/self._Mac[self.grid.nodes[self._row, :]]]
        self.t_plot = [0]

        flag = self._road_flag
        self._road  = np.where(flag == 1)[0]
        self._ditch = np.where(flag == 0)[0]
        self._is_ditch = np.zeros(grid.number_of_nodes, dtype=bool)
        self._is_ditch[self._ditch] = True

        _, self._inv = np.unique(grid.node_y[self._ditch], return_inverse=True)
        self._n_rows = self._inv.max() + 1                 # row 0 = outlet (lowest y)
        self._n_per_row = np.bincount(self._inv, minlength=self._n_rows)

        g = grid
        exit_nodes = np.unique(np.concatenate([g.nodes[0, :], g.nodes[:, -1]]))
        exit_nodes = exit_nodes[~self._is_ditch[exit_nodes]]
        self._exit = exit_nodes
        self._is_exit = np.zeros(g.number_of_nodes, dtype=bool)
        self._is_exit[exit_nodes] = True

        # interior neighbor each exit node borrows its slope from
        donor = np.arange(g.number_of_nodes)
        donor[g.nodes[0, :]]   = g.nodes[1, :]        # bottom row: node above
        donor[g.nodes[1:, -1]] = g.nodes[1:, -2]      # right column: node to the left
        donor[g.nodes[0, -1]]  = g.nodes[1, -2]       # bottom-right corner: diagonal
        self._donor = donor

        # right-column nodes, excluding the corner so it isn't counted twice
        self._right = g.nodes[1:, -1]

        self._ditch_col = self._ditch % grid.number_of_node_columns
        z0 = self._topographic_elev[self._ditch]
        starts = np.concatenate(([0], np.cumsum(self._n_per_row)[:-1]))
        order = np.lexsort((z0, self._inv))
        tcol0 = self._ditch_col[order[starts]]

        # one continuous channel: use the most common thalweg column for every row
        self._tcol = np.full(self._n_rows, np.bincount(tcol0).argmax())

    @property
    def mannings_n(self):
        """Manning's roughness at each node"""
        return self.n_t

#%%
    ## ======================================================
    ## Calculate differential
    ## ======================================================
    def dmdt(self, Maf, dt, stage=0):
        dx, dy = self.grid.dx, self.grid.dy
        nn = self.grid.number_of_nodes
        road, ditch, inv = self._road, self._ditch, self._inv
        n_rows, n_per = self._n_rows, self._n_per_row

        z_init = self._topographic_elev.copy()
        E = np.zeros(nn)
        self._unit_discharge = self._Q0 / dx
        self._slope_safe = np.maximum(self._S0, self._min_slope)

        sediment_influx = np.zeros(nn)
        sediment_outflux = np.zeros(nn)

        # ---------- road surface ----------
        Mc = self._phi_c_a[road]*self._Sac[road]*(1-self._phi_f_a[road])*self._rho_s*self._area
        A_f = np.clip(Maf[road] / Mc, 0.0, 1.0)    # areal fraction of fines (start of step, for roughness)
        self.n_t[road] = self._n_c + A_f*(self._n_f - self._n_c)
        self.n_t[ditch] = self._n_t_ditch

        if stage == 0 or not self._reuse_hydrology or self._hyd is None:
            y_d8 = ((self.n_t[road]*self._unit_discharge[road]) / np.sqrt(self._slope_safe[road]))**(3/5)
            self._topographic_elev[road] = z_init[road] + y_d8
            self._fa.run_one_step()
            self._df.map_depressions()
            Q_flood = self.grid.at_node['surface_water__discharge'].copy()
            q_flood = Q_flood / dx
            S_full = np.maximum(self.grid.at_node['topographic__steepest_slope'], self._min_slope)
            S_full[self._exit] = S_full[self._donor[self._exit]]
            S_flood = S_full[road]
            S_cap = np.maximum(S_flood, self._slope_floor*self._longitudinal_slope)
            rec = self._receiver_node.copy()
            stack = np.flipud(self._node_stack).copy()
            self._topographic_elev[road] = z_init[road]
            self._hyd = (Q_flood, q_flood, S_cap, rec, stack)
        else:
            Q_flood, q_flood, S_cap, rec, stack = self._hyd   # stage 1's flooded hydrology

        K_road = 10**(-4.348) / (self._d50**0.811)
        A_road = self._rho_w*self._g*S_cap**0.7*q_flood[road]**0.6*self._n_f**1.5
        self.f_s[road] = (self._n_f / self.n_t[road])**1.5
        self.shear_stress[road] = A_road * self.n_t[road]**(-0.9)
        excess = np.maximum(self.shear_stress[road] - self._tau_c, 0.0)
        E[road] = K_road*excess**2.457*dx
        M_c = np.zeros(nn)                      # fines that fill the pores [kg]; 0 = no A_f term
        if self._fines_exposure:
            M_c[road] = Mc
        D = np.full(nn, np.inf)                 # most fines a node can release [kg/s]
        if self._k_detach is not None:
            D[road] = self._k_detach*excess*self._area

        # ---------- route road sediment; ditch nodes are skipped ----------
        _route_road(stack, rec, self._is_ditch, self._is_exit, q_flood, Maf, E, D, M_c, dt,
                    sediment_influx, sediment_outflux)

        # ---------- ditch hydraulics: one channel per row ----------
        K_ditch = 10**(-4.348) / (self._d50_ditch**0.811)
        y = self.grid.node_y
        rec_d = rec[ditch]
        crossing = (rec_d != ditch) & (y[rec_d] < y[ditch])    # flagging which ditch nodes send flow downstream
        Q_r = np.bincount(inv, weights=np.where(crossing, Q_flood[ditch], 0.0), minlength=n_rows) # total flow per row
        Q_r[0] = Q_flood[ditch][inv == 0].sum()    # flow arriving at/through the bottom row

        zbar = np.bincount(inv, weights=z_init[ditch], minlength=n_rows) / n_per #mean bed elevation per row
        S_r = np.full(n_rows, self._min_slope) #creating a slope array for ditch
        S_r[1:] = np.maximum((zbar[1:] - zbar[:-1]) / dy, self._min_slope) #slope over mean bed elevations
        S_r[0] = S_r[1]  #bottom row slope so flow can leave the ditch

        ditch_t = self._ditch_treatment
        if ditch_t in ("bare", "sg", "rk"):
            Mc_ditch = self._phi_c_a[ditch]*self._Sac[ditch]*(1-self._phi_f_a[ditch])*self._rho_s*self._area
            zed_ditch = np.clip(Maf[ditch] / Mc_ditch, 0.0, 1.0)
            n_node = self._n_t_ditch + zed_ditch*(self._n_f_ditch - self._n_t_ditch)
        else:
            n_node = np.full(ditch.size, self._n_t_ditch)

        self.n_t[ditch] = n_node
        n_row = np.bincount(inv, weights=n_node, minlength=n_rows) / n_per   # one n per row

        # Ditch hydraulics, one lumped channel per row. Flow width is taken as
        # W = sqrt(6 R / 0.718) with area A = W*R; combined with Manning's
        # equation this gives R = (n Q / sqrt(6 S / 0.718))**(6/13).
        # The shear-stress partitioning exponent 24/13 (the road uses 1.5) is
        # from Alvis et al. (2024), Earth Surface Processes and Landforms.
        # Both relations assume the flow is wide and shallow, so the wetted
        # perimeter is approximately the flow width and the hydraulic radius R
        # is approximately the flow depth. Check that this holds for the ditch
        # being modelled (width much larger than depth) before changing them.
        # With the slope clamped at min_slope = 1e-3, a 37-day test run (seed 0)
        # gave a median depth of 7 mm and a median width/depth of 35. Depth never
        # exceeded 14 cm, and no sample had width/depth below 10. With the old
        # 1e-8 minimum, flat or adverse-slope rows gave up to 2 m depth, because
        # R scales as slope**(-3/13). Re-check this if the ditch bed, discharge or
        # min_slope change.
        R_r  = ((n_row*Q_r) / np.sqrt(6*S_r/0.718))**(6/13)
        fs_d = (self._n_f_ditch / n_row)**(24/13)                            # per row
        tau_r = self._rho_w*self._g*R_r*S_r*fs_d
        q_s = K_ditch*np.maximum(tau_r - self._tau_c_ditch, 0.0)**2.457 #qs for each row
        W_r = np.minimum(np.sqrt(6*R_r/0.718), n_per*dx) #flow width
        E_row = q_s*W_r

        cols = self._ditch_col
        cmin, cmax = cols.min(), cols.max()
        z_d = z_init[ditch]

        tcol = self._tcol

        n_wet = np.clip(np.rint(W_r/dx), 1, n_per)
        lo = np.clip(tcol - (n_wet - 1)//2, cmin, cmax - n_wet + 1)   # keep strip inside the ditch
        hi = lo + n_wet - 1
        self._wet = (cols >= lo[inv]) & (cols <= hi[inv])

        self.f_s[ditch] = fs_d[inv]
        self.shear_stress[ditch] = tau_r[inv]

        # ---------- save for ditch ----------
        self._E_row = E_row

        dM = sediment_influx - sediment_outflux
        dM[ditch] = 0.0              # ditch is updated outside RK4
        return (dM, sediment_influx, sediment_outflux)

    def _ditch_step(self, Maf, dt, lat_in, E_row, wet):
        ditch, inv = self._ditch, self._inv
        n_rows = self._n_rows

        M_node = Maf[ditch]
        M_wet = np.where(wet, M_node, 0.0)
        M_row = np.bincount(inv, weights=M_wet, minlength=n_rows)       # available supply
        n_wet_row = np.bincount(inv, weights=wet, minlength=n_rows)

        row_in = np.zeros(n_rows)
        row_out = np.zeros(n_rows)
        up = 0.0
        for r in range(n_rows - 1, -1, -1):
            row_in[r] = lat_in[r] + up
            avail = max(M_row[r]/dt + row_in[r], 0.0)
            row_out[r] = min(E_row[r], avail)
            up = row_out[r]

        net_n = (row_in - row_out)[inv]
        share = M_wet / np.maximum(M_row[inv], 1e-30)
        dM_node = np.where(net_n < 0, net_n*share, net_n/n_wet_row[inv])
        dM_node = np.where(wet, dM_node, 0.0)                           # dry nodes untouched

        Maf_new = Maf.copy()
        Maf_new[ditch] = np.maximum(M_node + dt*dM_node, 0.0)
        return Maf_new, row_in, row_out, n_wet_row

    ## ======================================================
    ## RK4 single step (fixed dt)
    ## ======================================================
    def rk4_step(self, Maf, dt):
        k1, s1, o1 = self.dmdt(Maf, dt);              E1 = self._E_row.copy(); W1 = self._wet.copy()
        k2, s2, o2 = self.dmdt(Maf + 0.5*dt*k1, dt, stage=1)
        k3, s3, o3 = self.dmdt(Maf + 0.5*dt*k2, dt, stage=2)
        k4, s4, o4 = self.dmdt(Maf + dt*k3, dt, stage=3)

        infl  = (s1 + 2*s2 + 2*s3 + s4) / 6.0
        outfl = (o1 + 2*o2 + 2*o3 + o4) / 6.0
        
        Maf_rk = Maf + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

        lat_in = np.bincount(self._inv, weights=infl[self._ditch], minlength=self._n_rows)
        Maf_d, row_in, row_out, n_wet_row = self._ditch_step(Maf, dt, lat_in, E1, W1)
        Maf_rk[self._ditch] = Maf_d[self._ditch]

        outfl[self._ditch] = np.where(W1, (row_out/n_wet_row)[self._inv], 0.0)
        self.sediment_influx[:]  = infl
        self.sediment_outflux[:] = outfl
        self.step_lat    = lat_in.sum()
        self.step_outlet = row_out[0]
        self.outlet_flux = row_out[0]

        return Maf_rk

    ## ======================================================
    ## Forward Euler single step (fixed dt): one evaluation of dmdt
    ## ======================================================
    def euler_step(self, Maf, dt):
        k1, s1, o1 = self.dmdt(Maf, dt)
        E1 = self._E_row.copy(); W1 = self._wet.copy()

        infl, outfl = s1.copy(), o1.copy()
        Maf_e = Maf + dt*k1

        lat_in = np.bincount(self._inv, weights=infl[self._ditch], minlength=self._n_rows)
        Maf_d, row_in, row_out, n_wet_row = self._ditch_step(Maf, dt, lat_in, E1, W1)
        Maf_e[self._ditch] = Maf_d[self._ditch]

        outfl[self._ditch] = np.where(W1, (row_out/n_wet_row)[self._inv], 0.0)
        self.sediment_influx[:]  = infl
        self.sediment_outflux[:] = outfl
        self.step_lat    = lat_in.sum()
        self.step_outlet = row_out[0]
        self.outlet_flux = row_out[0]

        return Maf_e

    def run_one_step(self, dt):
        """Advance solution by time interval dt.
        """
        road, ditch = self._road, self._ditch

        self._storm_dt = dt*86400
        self._Sa_init = self._Sa.copy()

        self._Q0 = self._discharge.copy()
        self._S0 = self._slope.copy()

        self.lat_total = 0.0
        self.outlet_total = 0.0
        nb = self.grid.nodes[0, :]                        # bottom row, columns 0..ncols-1
        bd = self._is_ditch[nb]                           # ditch columns on that row
        self.bottom_by_col = np.zeros(nb.size)            # kg this call, per column
        self.right_by_row = np.zeros(self._right.size)
        ## ======================================================
        ## INTEGRATION LOOP
        ## ======================================================
        t = 0
        self._step_dt = self._dt_init   # [s]
        M0 = self._Maf.sum()    # fines mass before integration, for the closure check
        self.Maf_min = self._Maf.min()   # lowest fines mass on any node during this call (should be >= 0)

        while t < self._storm_dt:
            self._step_dt = min(self._step_dt, self._storm_dt - t)
            dtc = self._step_dt
            t += dtc

            step = self.euler_step if self._integrator == "euler" else self.rk4_step
            self._Maf[:] = step(self._Maf, dtc)
            self.Maf_min = min(self.Maf_min, self._Maf.min())

            self.bottom_by_col += np.where(bd, 0.0, self.sediment_outflux[nb]) * dtc
            self.right_by_row  += self.sediment_outflux[self._right] * dtc
            self.bottom_by_col[bd] += self.step_outlet * dtc / bd.sum() 
            self.lat_total += self.step_lat * dtc
            self.outlet_total += self.step_outlet * dtc

        # Mass closure: change in stored fines + fines exported at the bottom
        # and right edges must be zero.
        exported = self.bottom_by_col.sum() + self.right_by_row.sum()
        resid = (self._Maf.sum() - M0) + exported
        assert abs(resid) < 1e-9 * max(M0, 1.0), f"mass leak: {resid:.3e} kg"

        Maf_crit = self._phi_c_a*self._Sac*(1-self._phi_f_a)*self._rho_s*self._area
                
        gt = np.where(self._Maf > Maf_crit)[0]
        lt = np.where(self._Maf <= Maf_crit)[0]

        self._Saf[lt] = self._Maf[lt]/\
            (self._phi_c_a[lt]*(1-self._phi_f_a[lt])*self._rho_s*self._area)
        self._Saf[gt] = self._Maf[gt]/((1 - self._phi_f_a[gt])*self._rho_s*self._area) \
            + self._Sac[gt]*(1 - self._phi_c_a[gt])

        self._Sa[:] = np.maximum(self._Sac, self._Saf)

        #for ditch grid
        #self.Maf_plot.append(self._Maf[self.grid.nodes[self._row, 9:]]/self._Mac[self.grid.nodes[self._row, 9:]])
        self.Maf_plot.append(self._Maf[self.grid.nodes[self._row, :]]/self._Mac[self.grid.nodes[self._row, :]])
        self.t_plot.append(t)

        self._topographic_elev += (
            self._Sa - self._Sa_init
        )
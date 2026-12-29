"""Landlab component for road erosion processes including 
pumping, crushing, scattering (and by default, flow rerouting)
"""

from landlab import Component
import numpy as np


class TruckPassErosion(Component):
    r"""Calculate sediment depths for forest road cross section layers based
    on traffic-induced, erosion-enhancing processes: pumping, crushing,
    scattering (and by default, flow rerouting).

    
    References
    ----------
    Alvis, A. D., Luce, C. H., & Istanbulluoglu, E. (2023). How does traffic 
    affect erosion of unpaved forest roads? Environmental Reviews, 31(1), 
    182–194. https://doi.org/10.1139/er-2022-0032
    """

    _name = "TruckPassErosion"

    _unit_agnostic = False
    
    _info = {
        "active__depth": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "depth of active layer of sediment of the road cross\
                section",
        },
        "active__depth_fines": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "depth of fine sediment in the active layer",
        },
        "active__depth_coarse": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "depth of coarse sediment in the active layer",
        },
        "active__mass": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of sediment in the active layer",
        },
        "active__mass_fines": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of fine sediment in the active layer",
        },
        "active__mass_coarse": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of coarse sediment in the active layer",
        },
        "ballast__depth": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "depth of ballast layer of the road cross section",
        },
        "ballast__depth_fines": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "depth of fine sediment in the ballast layer",
        },
        "ballast__depth_coarse": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "depth of coarse sediment in the ballast layer",
        },
        "ballast__mass": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of sediment in the ballast layer",
        },
        "ballast__mass_fines": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of fine sediment in the ballast layer",
        },
        "ballast__mass_coarse": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of coarse sediment in the ballast layer",
        },
        "scattering__flux": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of sediment scattered in the surfacing layer",
        },
        "sediment__added": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of fine sediment added to active layer",
        },
        "sediment__pumped": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of fine sediment made available in active layer\
                    due to pumping",
        },
        "sediment__scattered": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of fine sediment made available in active layer\
                    due to scattering",
        },
        "surfacing__depth": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "depth of surfacing layer of the road cross section",
        },
        "surfacing__depth_fines": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "depth of fine sediment in the surfacing layer",
        },
        "surfacing__depth_coarse": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "depth of coarse sediment in the surfacing layer",
        },
        "surfacing__mass": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of sediment in the surfacing layer",
        },
        "surfacing__mass_fines": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of fine sediment in the surfacing layer",
        },
        "surfacing__mass_coarse": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of coarse sediment in the surfacing layer",
        },
        "topographic__elevation": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "Land surface topographic elevation",
        },
    }
    
    def __init__(
        self, 
        grid, 
        centerline,
        half_width,
        full_tire,
        truck_num = 5,
        rho_s = 2650, #kg/m^3
        porosity_c = 0.35,
        porosity_f = 0.35,
        u_ps = 2.18e-4, #(10.3g/m2) converted to kg/node
        u_pb = 2.3e-6, #current best guess
        k_cs = 6e-7, #current best guess
        k_cb = 2e-7, #current best guess
        scat_loss = 8e-4, #current best guess,
        compression = 7e-4, #current best guess,
        d95 = 0.019,
        F_af0 = 0.5, #initial fraction of fines in interstitial spaces of coarse in active layer
        F_sf0 = 1,
        F_bc0 = 0.5,
        phi_limit = 0.28,
        long_var = None,          # None, "phi_limit", "F_af0", or "both"
        long_var_amp = 0.05,      # fractional amplitude (factor = 1 + amp*sin(...))
        long_var_harmonics = (4, 5),   # one harmonic per tire track
        long_var_phases = (0.0, 0.0),  # radians, one per tire track
        max_rut=0.02,
        ditch_al = 0.001,
        porosity_ditch = 0.35,
    ):
        """Initialize TruckPassErosion.

        Parameters
        ----------
        grid : ModelGrid
            Landlab ModelGrid object
        centerline : arraylike of int
            The location of the centerline of the road surface. 
            If using a real DEM, this should be an array that has 
            been pre-extracted. If using a synthetic, rectangular 
            grid, this should be the lower boundary's center node.
        half_width : int
            Number of nodes the truck extends to either side of 
            the centerline of the road. This is dependent on the
            node spacing of the grid.
        full_tire : boolean
            Flag to indicate whether the node spacing is that of a
            full tire width or half tire width.
        truck_num : float
            Average number of trucks to pass over a road segment in a day. May
            be fractional: the leftover fraction is carried to later days, so
            0.25 gives one pass every fourth day.
        u_ps : float
            Pumping rate from surfacing to active layer per truck pass [kg/truck]
        u_pb : float
            Pumping rate from ballast to surfacing per truck pass [kg/truck]
        k_cs : float
            Crushing rate per truck pass in the surfacing [kg/truck]
        k_cb : float
            Crushing rate per truck pass in the ballast [kg/truck]
        scat_loss : float
            Scattering depth scale per truck pass [m/truck]. It is multiplied
            by the unfilled fraction of the active layer's coarse pores
            (1 - Saf/Sac), the rut factor, (1 - porosity), rho_s and the node
            area to give the mass scattered [kg], so it is a depth, not a
            mass.
        compression : float
            Amount by which the soil porosity decreases [-/truck]
        phi_limit : float
            Minimum allowable porosity [-]
        max_rut : float
            Largest rut depth [m], measured as the drop of the road surface below
            its initial level. Scattering tapers to zero as a rut approaches this
            depth, and at this depth both scattering and compaction stop.
        long_var : str or None
            Variable to vary over time ("phi_limit", "F_af0", "F_sf0", "F_bc0", "scat_loss", "all", or None)
        long_var_amp : float
            Fractional amplitude of the oscillation
        long_var_harmonics : tuple of int
            Harmonics for the oscillation
        long_var_phases : tuple of float
            Phases for the oscillation
        """

        super().__init__(grid)
        self._area = grid.dx*grid.dy

        # Store grid and parameters
        self._grid = grid
        self._rho_s = rho_s
        self._scat_loss = scat_loss
        self._comp = compression
        self._d95 = d95
        self._F_af0 = F_af0
        self._F_sf0 = F_sf0
        self._F_bc0 = F_bc0
        self._phi_limit = phi_limit
        if long_var not in (None, "phi_limit", "F_af0", "F_sf0", "F_bc0", "all"):
            raise ValueError("long_var must be None, 'phi_limit', 'F_af0', 'F_sf0', 'F_bc0', or 'all'")
        self._long_var = long_var
        self._long_amp = long_var_amp
        self._long_harm = long_var_harmonics
        self._long_phase = long_var_phases
        self._max_rut = max_rut
        self._ditch_al = ditch_al

        self._road_flag = grid.at_node["flag"]
        self._road = np.where(self._road_flag==1)[0]
        self._ditch = np.where(self._road_flag==0)[0]


        #Get porosity as fields for each layer
        if "phi_c_a" in grid.at_node:
            self._phi_c_a = grid.at_node["phi_c_a"]
        else:
            self._phi_c_a = grid.add_ones("phi_c_a", at="node", dtype=float)
            self._phi_c_a *= porosity_c
        
        if "phi_f_a" in grid.at_node:
            self._phi_f_a = grid.at_node["phi_f_a"]
        else:
            self._phi_f_a = grid.add_ones("phi_f_a", at="node", dtype=float)
            self._phi_f_a *= porosity_f

        if "phi_c_s" in grid.at_node:
            self._phi_c_s = grid.at_node["phi_c_s"]
        else:
            self._phi_c_s = grid.add_ones("phi_c_s", at="node", dtype=float)
            self._phi_c_s *= porosity_c
        
        if "phi_f_s" in grid.at_node:
            self._phi_f_s = grid.at_node["phi_f_s"]
        else:
            self._phi_f_s = grid.add_ones("phi_f_s", at="node", dtype=float)
            self._phi_f_s *= porosity_f

        if "phi_c_b" in grid.at_node:
            self._phi_c_b = grid.at_node["phi_c_b"]
        else:
            self._phi_c_b = grid.add_ones("phi_c_b", at="node", dtype=float)
            self._phi_c_b *= porosity_c

        if "phi_f_b" in grid.at_node:
            self._phi_f_b = grid.at_node["phi_f_b"]
        else:
            self._phi_f_b = grid.add_ones("phi_f_b", at="node", dtype=float)
            self._phi_f_b *= porosity_f

        self._phi_c_a[self._ditch] = porosity_ditch
        self._phi_f_a[self._ditch] = porosity_ditch

        # NOTE: u_pb, k_cs and k_cb are calibrated rates converted to kg/node
        # using the INITIAL porosities. They are intentionally not rebuilt as
        # compression lowers phi_*_s / phi_*_b during a run.
        self._u_ps = u_ps #already in kg/node, no conversion needed
        self._u_pb = self._phi_c_b*u_pb*(1-self._phi_f_b)*self._rho_s*self._area
        self._k_cs = self._phi_c_s*k_cs*(1-self._phi_f_s)*self._rho_s*self._area
        self._k_cb = self._phi_c_b*k_cb*(1-self._phi_f_b)*self._rho_s*self._area

        self._centerline = centerline
        self._half_width = half_width
        self._full_tire = full_tire
        
        # Get initial total sediment depth (storage)  
        # and the depth of fines/coarse  material for each layer
        self._Sa = grid.at_node["active__depth"]
        self._Ss = grid.at_node["surfacing__depth"]
        self._Sb = grid.at_node["ballast__depth"]

        # Get elevation fields
        self._topographic_elev = grid.at_node['topographic__elevation']

        if "ballast__elevation" in grid.at_node:
            self._ballast_elev = grid.at_node["ballast__elevation"]
        else:
            self._ballast_elev = grid.add_zeros(
                "ballast__elevation", at="node", dtype=float
            )
            self._ballast_elev[:] = (
                self._topographic_elev - self._Sa \
                - self._Ss
            )
        
        if "surfacing__elevation" in grid.at_node:
            self._surfacing_elev = grid.at_node["surfacing__elevation"]
        else:
            self._surfacing_elev = grid.add_zeros(
                "surfacing__elevation", at="node", dtype=float
            )
            self._surfacing_elev[:] = (
                self._topographic_elev - self._Sa
            )
        
        # Get average number of trucks per day
        self._truck_num_avg = truck_num
        self._truck_carry = 0.0   # fraction of a truck carried to the next day
        # self._mass_cons = 0

        if "Faf0" in grid.at_node:
            self._F_af0 = grid.at_node["Faf0"]
        else:
            self._F_af0 = grid.add_ones("Faf0", at="node", dtype=float)
            self._F_af0 *= F_af0

        # Get depth and mass fields (if available)
        if "active__depth_coarse" in grid.at_node:
            self._Sac = grid.at_node["active__depth_coarse"]
        else:
            self._Sac = grid.add_zeros(
                "active__depth_coarse", at="node", dtype=float
            )
            self._Sac[self._road] = self._d95
            self._Sac[self._ditch] = self._ditch_al

        if "active__depth_fines" in grid.at_node:
            self._Saf = grid.at_node["active__depth_fines"]
        else:
            self._Saf = grid.add_zeros(
                "active__depth_fines", at="node", dtype=float
            )

        if "active__mass_coarse" in grid.at_node:
            self._Mac = grid.at_node["active__mass_coarse"]
        else:
            self._Mac = grid.add_zeros(
                "active__mass_coarse", at="node", dtype=float
            )
            self._Mac[:] = self._Sac*(1-self._phi_c_a)*self._rho_s*self._area

        if "active__mass_fines" in grid.at_node:
            self._Maf = grid.at_node["active__mass_fines"]
            Maf_crit = self._phi_c_a[self._road]*self._d95*(1-self._phi_f_a[self._road])*self._rho_s*self._area

            (greater_than_Maf_crit,) = np.where(self._Maf[self._road] > Maf_crit)
            (less_than_Maf_crit,) = np.where(self._Maf[self._road] <= Maf_crit)
            
            gt = self._road[greater_than_Maf_crit]
            lt = self._road[less_than_Maf_crit]

            self._Saf[lt] = self._Maf[lt]/\
                (self._phi_c_a[lt]*(1-self._phi_f_a[lt])*self._rho_s*self._area)
            self._Saf[gt] = self._Maf[gt]/((1-self._phi_f_a[gt])*self._rho_s*self._area) \
                + self._Sac[gt]*(1-self._phi_c_a[gt])

            self._Sa[:] = np.maximum(self._Sac, self._Saf)
        else:
            self._Maf = grid.add_zeros(
                "active__mass_fines", at="node", dtype=float
            )
            self._Saf[:] = self._F_af0*self._Sac
            if self._long_var in ("F_af0", "all"):
                self._Saf[self._road] *= self._faf0_longitudinal_factor()[self._road]
            self._Sa[:] = np.maximum(self._Sac, self._Saf)
            self._Maf[:] = self._Saf*(1-self._phi_f_a)*self._rho_s*self._area*self._phi_c_a

        # Initialize output fields
        self.initialize_output_fields()
        self._sed_added = grid.at_node["sediment__added"]
        self._sed_scat = grid.at_node["sediment__scattered"]
        self._sed_pump = grid.at_node["sediment__pumped"]

        self._Ssf = grid.at_node["surfacing__depth_fines"]
        self._Ssc = grid.at_node["surfacing__depth_coarse"]
        self._Sbf = grid.at_node["ballast__depth_fines"]
        self._Sbc = grid.at_node["ballast__depth_coarse"]	

        self._Ma = grid.at_node["active__mass"]
        self._Ms = grid.at_node["surfacing__mass"]
        self._Msf = grid.at_node["surfacing__mass_fines"]
        self._Msc = grid.at_node["surfacing__mass_coarse"]
        self._Mb = grid.at_node["ballast__mass"]
        self._Mbf = grid.at_node["ballast__mass_fines"]
        self._Mbc = grid.at_node["ballast__mass_coarse"]
        
        self._Ssc[:] = self._Ss.copy()
        
        self._Ssf[:] = self._F_sf0*self._Ssc
        self._Sbf[:] = self._Sb.copy()
        self._Sbc[:] = self._F_bc0*self._Sbf

        self._Ma[:] = self._Mac + self._Maf
        self._Msc[:] = self._Ssc*(1-self._phi_c_s)*self._rho_s*self._area
        self._Msf[:] = self._Ssf*(1-self._phi_f_s)*self._rho_s*self._area*self._phi_c_s
        self._Ms[:] = self._Msf + self._Msc
        self._Mbc[:] = self._Sbc*(1-self._phi_c_b)*self._rho_s*self._area*self._phi_f_b
        self._Mbf[:] = self._Sbf*(1-self._phi_f_b)*self._rho_s*self._area
        self._Mb[:] = self._Mbf + self._Mbc

        # initial surface level, which rut depth is measured from
        self._rut_datum = self._surface_level(slice(None))

    @property
    def sed_added(self):
        """The mass of fine sediment added to the active layer at
        each node"""
        return self._sed_added
    
    @property
    def sed_scattered(self):
        """The mass of fine sediment made available in the active layer at
        each node due to scattering"""
        return self._sed_scat
    
    @property
    def sed_pumped(self):
        """The mass of fine sediment added to the active layer at
        each node due to pumping"""
        return self._sed_pump

    def _row_factor(self, nodes, track_idx):
        """Sinusoidal factor 1 + amp*sin(2*pi*h*s + phase) for the given nodes,
        where s in [0,1] is the along-road position (grid row) and h/phase
        are the harmonic and phase of tire track `track_idx` (0 or 1)."""
        nrows, ncols = self._grid.shape
        rows = np.asarray(nodes) // ncols
        s = rows / max(nrows - 1, 1)
        return 1.0 + self._long_amp*np.sin(
            2*np.pi*self._long_harm[track_idx]*s + self._long_phase[track_idx])

    def _faf0_longitudinal_factor(self):
        """Per-node multiplier for the initial F_af0 (1 everywhere except
        the columns each tire track can occupy: track +/- 1 column shift)."""
        factor = np.ones(self._grid.number_of_nodes)
        center = (self._grid.nodes[:, self._centerline]
                  if np.ndim(self._centerline) == 0 else self._centerline)
        hw = self._half_width
        offs = [np.arange(-hw-3, -hw+3), np.arange(hw-2, hw+4)]  # tracks 0, 1
        for i, o in enumerate(offs):
            nodes = np.unique(np.concatenate([center + k for k in o]))
            factor[nodes] = self._row_factor(nodes, i)
        return factor

    def _surface_level(self, nodes):
        """Height [m] of the road surface above the base of the ballast."""
        return (np.maximum(self._Sbf[nodes], self._Sbc[nodes])
                + np.maximum(self._Ssc[nodes], self._Ssf[nodes])
                + np.maximum(self._Sac[nodes], self._Saf[nodes]))

    def _rut_depth(self, nodes):
        """Rut depth [m]: drop of the road surface below its initial level."""
        return self._rut_datum[nodes] - self._surface_level(nodes)

    def _layer_depth(self, Mc, Mf, phi_c, phi_f):
        """Depth [m] of a coarse layer whose pores hold fines (the larger of its
        coarse and fines depths), from its masses per node and porosities."""
        k = self._rho_s*self._area
        Sc = Mc/((1 - phi_c)*k)
        overfill = Mf/((1 - phi_f)*k) + Sc*(1 - phi_c)   # fines above the coarse grains
        return np.where(Mf > phi_c*Sc*(1 - phi_f)*k, overfill, Sc)

    def _compress(self, track, idx, phi_limit, q_scat_c, q_scat_f):
        """Lower the four porosity fields on track[idx] by comp*Saf/Sac (the
        same rule for half- and full-tire modes), but never below `phi_limit`
        (scalar or one value per node of `track`). A value already under the
        limit is left unchanged, not raised to it. Compaction is also cut back
        so that, with this pass's scattering (`q_scat_c`, `q_scat_f`: kg per node
        of `track`), it does not take the surface more than `max_rut` below its
        initial level."""
        nodes = track[idx]
        dphi = self._comp*(self._Saf[nodes]/self._Sac[nodes])
        limit = np.broadcast_to(phi_limit, track.shape)[idx]

        ballast = np.maximum(self._Sbf[nodes], self._Sbc[nodes])

        def surface(dphi):   # surface level if porosities drop by dphi
            pcs, pfs, pca, pfa = (
                np.maximum(a[nodes] - dphi, np.minimum(a[nodes], limit))
                for a in (self._phi_c_s, self._phi_f_s, self._phi_c_a, self._phi_f_a))
            return (ballast
                    + self._layer_depth(self._Msc[nodes] - q_scat_c[idx],
                                        self._Msf[nodes] - q_scat_f[idx], pcs, pfs)
                    + self._layer_depth(self._Mac[nodes],
                                        self._Maf[nodes] + q_scat_f[idx], pca, pfa))

        before = surface(0.0)
        drop = before - surface(dphi)                                   # by this pass
        room = self._max_rut - (self._rut_datum[nodes] - before)        # left before the cap
        dphi = dphi*np.clip(room/np.maximum(drop, 1e-30), 0.0, 1.0)
        for arr in (self._phi_c_s, self._phi_f_s, self._phi_c_a, self._phi_f_a):
            arr[nodes] = np.maximum(arr[nodes] - dphi, np.minimum(arr[nodes], limit))

    def _build_track_sets(self):
        """Build the node-index sets for every tire-wander option once.

        Returns dicts keyed by wander option ("center", "right", "left" in
        half-tire mode; "right", "left" in full-tire mode): the list of track
        arrays, and the road nodes those tracks touch (whose layer depths
        need refreshing after a truck pass).
        """
        #Grab center location of road if given a node, else use the array given
        if np.ndim(self._centerline) == 0:
            self._center = self._grid.nodes[:, self._centerline]
        else:
            self._center = self._centerline

        if self._full_tire == False:
            self._center_tracks = [
                np.concatenate((self._center-self._half_width-2, self._center-self._half_width-1,\
                self._center-self._half_width, self._center-self._half_width+1)),\
                np.concatenate((self._center+self._half_width-1, self._center+self._half_width,\
                self._center+self._half_width+1, self._center+self._half_width+2))
                ]
            self._out_center_close = [
                np.concatenate((self._center-self._half_width-3, self._center-self._half_width+2,\
                    self._center-self._half_width-4, self._center-self._half_width+3,)),\
                np.concatenate((self._center+self._half_width-2,self._center+self._half_width+3,\
                    self._center+self._half_width-3, self._center+self._half_width+4,)),\
                ]
            self._out_center_far = [
                np.concatenate((self._center-self._half_width-5, self._center-self._half_width+4,\
                    self._center-self._half_width-6, self._center-self._half_width+5,)),\
                np.concatenate((self._center+self._half_width-4, self._center+self._half_width+5,\
                    self._center+self._half_width-5, self._center+self._half_width+6,)),\
            ]

            self._right_tracks = [self._center_tracks[0]+1, self._center_tracks[1]+1]
            self._out_right_close = [self._out_center_close[0]+1, self._out_center_close[1]+1]
            self._out_right_far = [self._out_center_far[0]+1, self._out_center_far[1]+1]

            self._left_tracks = [self._center_tracks[0]-1, self._center_tracks[1]-1]
            self._out_left_close = [self._out_center_close[0]-1, self._out_center_close[1]-1]
            self._out_left_far = [self._out_center_far[0]-1, self._out_center_far[1]-1]

            track_sets = {
                "center": [self._center_tracks[0], self._center_tracks[1], self._out_center_close[0],\
                    self._out_center_close[1], self._out_center_far[0], self._out_center_far[1]],
                "right": [self._right_tracks[0], self._right_tracks[1], self._out_right_close[0],\
                    self._out_right_close[1], self._out_right_far[0], self._out_right_far[1]],
                "left": [self._left_tracks[0], self._left_tracks[1], self._out_left_close[0],\
                    self._out_left_close[1], self._out_left_far[0], self._out_left_far[1]],
            }

        elif self._full_tire == True:
            self._right_tracks = [np.concatenate((self._center-self._half_width+1,self._center-self._half_width)),\
                np.concatenate((self._center+self._half_width, self._center+self._half_width+1))]
            self._out_right = [np.concatenate((self._center-self._half_width+2, self._center-self._half_width-1)),\
                np.concatenate((self._center+self._half_width-1, self._center+self._half_width+2))]

            self._left_tracks = [self._right_tracks[0]-1, self._right_tracks[1]-1]
            self._out_left = [self._out_right[0]-1, self._out_right[1]-1]

            track_sets = {
                "right": [self._right_tracks[0], self._right_tracks[1], self._out_right[0],\
                    self._out_right[1]],
                "left": [self._left_tracks[0], self._left_tracks[1], self._out_left[0],\
                    self._out_left[1]],
            }
        else:
            raise ValueError("Invalid input used for full_tire. Must be True or False.")

        # road nodes touched by each option (tracks plus scatter targets)
        touched_sets = {
            key: np.intersect1d(np.concatenate(tracks), self._road)
            for key, tracks in track_sets.items()
        }
        return track_sets, touched_sets

    def calc_tire_tracks(self):
        """Pick the tire-wander option for one truck pass and return its tracks."""
        if not hasattr(self, "_track_sets"):
            self._track_sets, self._touched_sets = self._build_track_sets()

        if self._full_tire == False:
            val = np.random.choice(["center", "right",\
                "left"])#, p = [0.50,0.25,0.25])
        elif self._full_tire == True:
            val = np.random.choice(["right", "left"], p = [0.5,0.5])
        else:
            raise ValueError("Invalid input used for full_tire. Must be True or False.")

        self._tracks = self._track_sets[val]
        self._touched = self._touched_sets[val]
        return(self._tracks)

    def run_one_step(self):
        self._elev_init = self._topographic_elev.copy()
        self._ball_init = self._ballast_elev.copy()
        self._surf_init = self._surfacing_elev.copy()
        self._Ma_init = self._Ma.copy()
        self._Sa_init = self._Sa.copy()
        self._Saf_init = self._Saf.copy()
        self._Ms_init = self._Ms.copy()
        self._Ss_init = self._Ss.copy()
        self._Mb_init = self._Mb.copy()
        self._Sb_init = self._Sb.copy()
        # self.truck_num = np.random.poisson(self._truck_num_avg,1).item()
        self._truck_carry += self._truck_num_avg
        self.truck_num = int(np.floor(self._truck_carry + 1e-9))   # 1e-9: absorb float round-off
        self._truck_carry -= self.truck_num
        
        if self.truck_num == 0:
            self.tire_tracks = self.calc_tire_tracks()
            pass
        else:
            for _ in range(self.truck_num):
                self.tire_tracks = self.calc_tire_tracks() 
                if self._full_tire == False:
                    for i in range(len(self.tire_tracks[0:2])):
                        
                        # Scattering flux + compression
                        (less_than_Sac,) = np.where(self._Saf[self.tire_tracks[0:2][i]]<\
                            self._Sac[self.tire_tracks[0:2][i]])
                        
                        nodes = self.tire_tracks[0:2][i][less_than_Sac]
                        f_rut = np.clip(1.0 - self._rut_depth(nodes) / self._max_rut,
                                        0.0, 1.0)
                        scat_loss = self._scat_loss * f_rut  

                        q_scat_c = np.zeros(len(self._Saf[self.tire_tracks[0:2][i]]))
                        q_scat_f = np.zeros(len(self._Saf[self.tire_tracks[0:2][i]]))

                        q_scat_c[less_than_Sac] = scat_loss*\
                                        (1 - self._Saf[self.tire_tracks[0:2][i][less_than_Sac]]/\
                                        self._Sac[self.tire_tracks[0:2][i][less_than_Sac]])*\
                                        (1-self._phi_c_a[self.tire_tracks[0:2][i][less_than_Sac]])*\
                                        self._rho_s*self._area

                        q_scat_f[less_than_Sac] = scat_loss*\
                                        (1 - self._Saf[self.tire_tracks[0:2][i][less_than_Sac]]/\
                                        self._Sac[self.tire_tracks[0:2][i][less_than_Sac]])*\
                                        (1-self._phi_f_a[self.tire_tracks[0:2][i][less_than_Sac]])*\
                                        self._phi_c_a[self.tire_tracks[0:2][i][less_than_Sac]]*\
                                        self._rho_s*self._area

                        if self._long_var in ("phi_limit", "all"):
                            phi_limit = self._phi_limit*self._row_factor(
                                self.tire_tracks[0:2][i], i)
                        else:
                            phi_limit = self._phi_limit
                        (greater_than_phi_lim,) = np.where(self._phi_c_s[self.tire_tracks[0:2][i]] >= phi_limit)
                        self._compress(self.tire_tracks[0:2][i], greater_than_phi_lim, phi_limit, q_scat_c, q_scat_f)

                        self._Msc[self.tire_tracks[2:4][i]] += \
                            q_scat_c*3/4
                        self._Msc[self.tire_tracks[4:][i]] += \
                            q_scat_c*1/4
                        self._Msc[self.tire_tracks[0:2][i]] -= \
                            q_scat_c

                        self._Msf[self.tire_tracks[0:2][i]] -= \
                            q_scat_f
                        self._Maf[self.tire_tracks[0:2][i]] += \
                            q_scat_f
                        self._sed_added[self.tire_tracks[0:2][i]] += \
                            q_scat_f
                        self._sed_scat[self.tire_tracks[0:2][i]] += \
                            q_scat_f
                        
                        
                elif self._full_tire == True:
                    for i in range(len(self.tire_tracks[0:2])):
                        #Scattering flux
                        (less_than_Sac,) = np.where(self._Saf[self.tire_tracks[0:2][i]]<\
                            self._Sac[self.tire_tracks[0:2][i]])

                        nodes = self.tire_tracks[0:2][i][less_than_Sac]
                        f_rut = np.clip(1.0 - self._rut_depth(nodes) / self._max_rut,
                                        0.0, 1.0)
                        scat_loss = self._scat_loss * f_rut  

                        # if self._long_var in ("scat_loss", "all"):
                        #     scat_loss = scat_loss*self._row_factor(
                        #         self.tire_tracks[0:2][i], i)[less_than_Sac]
                        # else:
                        #     scat_loss = scat_loss

                        q_scat_c = np.zeros(len(self._Saf[self.tire_tracks[0:2][i]]))
                        q_scat_f = np.zeros(len(self._Saf[self.tire_tracks[0:2][i]]))
                        
                        q_scat_c[less_than_Sac] = scat_loss*\
                                        (1 - self._Saf[self.tire_tracks[0:2][i][less_than_Sac]]/\
                                         self._Sac[self.tire_tracks[0:2][i][less_than_Sac]])*\
                                        (1-self._phi_c_a[self.tire_tracks[0:2][i][less_than_Sac]])*\
                                        self._rho_s*self._area

                        q_scat_f[less_than_Sac] = scat_loss*\
                                        (1 - self._Saf[self.tire_tracks[0:2][i][less_than_Sac]]/\
                                         self._Sac[self.tire_tracks[0:2][i][less_than_Sac]])*\
                                        (1-self._phi_f_a[self.tire_tracks[0:2][i][less_than_Sac]])*\
                                        self._phi_c_a[self.tire_tracks[0:2][i][less_than_Sac]]*\
                                        self._rho_s*self._area

                        if self._long_var in ("phi_limit", "all"):
                            phi_limit = self._phi_limit*self._row_factor(
                                self.tire_tracks[0:2][i], i)
                        else:
                            phi_limit = self._phi_limit
                        (greater_than_phi_lim,) = np.where(self._phi_c_s[self.tire_tracks[0:2][i]] >= phi_limit)
                        self._compress(self.tire_tracks[0:2][i], greater_than_phi_lim, phi_limit, q_scat_c, q_scat_f)

                        self._Msc[self.tire_tracks[2:4][i]] += \
                            q_scat_c
                        self._Msc[self.tire_tracks[0:2][i]] -= \
                            q_scat_c

                        self._Msf[self.tire_tracks[0:2][i]] -= \
                            q_scat_f
                        self._Maf[self.tire_tracks[0:2][i]] += \
                            q_scat_f
                        self._sed_added[self.tire_tracks[0:2][i]] += \
                            q_scat_f
                        self._sed_scat[self.tire_tracks[0:2][i]] += \
                            q_scat_f

                #Pumping fluxes (this is per truck pass)
                self._q_ps = self._u_ps*np.ones(len(self._Ms))
                self._q_pb = self._u_pb*np.ones(len(self._Mb))

                #Crushing fluxes
                self._q_cs = self._k_cs*(self._Msc/(self._Msf + self._Msc))
                self._q_cb = self._k_cb*(self._Mbc/(self._Mbf + self._Mbc))

                #update surfacing post-scatter
                self._Msc[self.tire_tracks[0:2]] -= self._q_cs[self.tire_tracks[0:2]]
                self._Msf[self.tire_tracks[0:2]] += self._q_cs[self.tire_tracks[0:2]]\
                     - self._q_ps[self.tire_tracks[0:2]]\
                     + self._q_pb[self.tire_tracks[0:2]]

                #update ballast
                self._Mbc[self.tire_tracks[0:2]] -= self._q_cb[self.tire_tracks[0:2]]
                self._Mbf[self.tire_tracks[0:2]] += self._q_cb[self.tire_tracks[0:2]] - \
                    self._q_pb[self.tire_tracks[0:2]]

                #update fines in active layer         
                self._sed_added[self.tire_tracks[0:2]] += self._q_ps[self.tire_tracks[0:2]]
                self._sed_pump[self.tire_tracks[0:2]] += self._q_ps[self.tire_tracks[0:2]]
                self._Maf[self.tire_tracks[0:2]] += self._q_ps[self.tire_tracks[0:2]]
                
                # only nodes on the tracks / scatter targets changed in this pass
                road = self._touched
                k = self._rho_s * self._area

                # active layer
                phi_c, phi_f = self._phi_c_a, self._phi_f_a
                # coarse mass is conserved; its depth follows the current porosity
                self._Sac[road] = self._Mac[road]/((1-phi_c[road])*k)
                Maf_crit = phi_c[road]*self._Sac[road]*(1-phi_f[road])*k
                gt = road[self._Maf[road] > Maf_crit]
                lt = road[self._Maf[road] <= Maf_crit]
                self._Saf[lt] = self._Maf[lt]/(phi_c[lt]*(1-phi_f[lt])*k)
                self._Saf[gt] = self._Maf[gt]/((1 - phi_f[gt])*k) + self._Sac[gt]*(1 - phi_c[gt])

                # surfacing layer
                phi_c, phi_f = self._phi_c_s, self._phi_f_s
                self._Ssc[road] = self._Msc[road]/((1-phi_c[road])*k)
                Msf_crit = phi_c[road]*self._Ssc[road]*(1-phi_f[road])*k
                gt = road[self._Msf[road] > Msf_crit]
                lt = road[self._Msf[road] <= Msf_crit]
                self._Ssf[lt] = self._Msf[lt]/(phi_c[lt]*(1-phi_f[lt])*k)
                self._Ssf[gt] = self._Msf[gt]/((1-phi_f[gt])*k) \
                    + self._Ssc[gt]*(1-phi_c[gt])

                # ballast layer
                phi_c, phi_f = self._phi_c_b, self._phi_f_b
                self._Sbf[road] = self._Mbf[road]/((1-phi_f[road])*k)
                Mbc_crit = phi_f[road]*self._Sbf[road]*(1-phi_c[road])*k
                gt = road[self._Mbc[road] > Mbc_crit]
                lt = road[self._Mbc[road] <= Mbc_crit]
                self._Sbc[lt] = self._Mbc[lt]/(phi_f[lt]*(1-phi_c[lt])*k)
                self._Sbc[gt] = self._Mbc[gt]/((1-phi_c[gt])*k) \
                    + self._Sbf[gt]*(1-phi_f[gt])

        #update outputs
        self._Mb[:] = self._Mbf + self._Mbc
        self._Ms[:] = self._Msf + self._Msc
        self._Ma[:] = self._Maf + self._Mac
        road = self._road
        self._Sb[road] = np.maximum(self._Sbf[road], self._Sbc[road])
        self._Ss[road] = np.maximum(self._Ssf[road], self._Ssc[road])
        self._Sa[road] = np.maximum(self._Saf[road], self._Sac[road])

        self._ballast_elev += (
            self._Sb - self._Sb_init
            )

        self._surfacing_elev += (
            (self._Sb - self._Sb_init)
            + (self._Ss - self._Ss_init)
        )
        
        self._topographic_elev += (
            (self._Sb - self._Sb_init)
            + (self._Ss - self._Ss_init)
            + (self._Sa - self._Sa_init)
            )
        
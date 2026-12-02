"""Multi-layer soil water balance.

Torch port of ``pcse.soil.multilayer_waterbalance``. The layer loop and the
bisection for the dry-flow limit are the same algorithm as PCSE. Comparisons
that depend on a continuous state use ``torch.where`` so a batch of simulations
can run together and gradients flow through the selected branch.
"""

import datetime
import torch
from pcse import exceptions as exc
from pcse import signals
from pcse.base import SimulationObject
from diffwofost.physical_models.base import TensorParamTemplate
from diffwofost.physical_models.base import TensorRatesTemplate
from diffwofost.physical_models.base import TensorStatesTemplate
from diffwofost.physical_models.config import ComputeConfig
from diffwofost.physical_models.soil.soil_profile import SoilProfile
from diffwofost.physical_models.soil.soil_profile import _as_tensor
from diffwofost.physical_models.traitlets import Tensor
from diffwofost.physical_models.utils import Afgen


class WaterBalanceLayered(SimulationObject):
    """Layered water balance for soil water availability and crop water stress.

    The single-layer free-drainage balance cannot represent texture changes
    through the profile, and it makes rainfall available to every root on the
    day it falls. This balance still uses a daily step. Downward and upward
    flow follow the hydraulic head and the soil conductivity, combined in the
    matric flux potential.

    Two flows are computed. The dry flow follows the suction gradient between
    layers and may be upward. The wet flow follows gravity and the current
    conductivity and is downward. Downward flow is the larger of the two,
    limited so a layer does not pass saturation and does not fall below field
    capacity. Upward flow is the dry flow when it is negative, limited to half
    of the amount that would equalise the two layers.

    Layer thickness should stay at least 10 to 20 cm, because a thinner top
    layer fills in one day and the daily step cannot infiltrate the storm.
    The maximum rootable depth must fall on a layer boundary.

    The soil profile comes from ``SoilProfileDescription``. See ``SoilProfile``
    and ``SoilLayer`` for the layer properties.

    **Simulation parameters**

    | Name   | Description                                      | Unit    |
    |--------|--------------------------------------------------|---------|
    | NOTINF | Maximum fraction of rain that does not infiltrate| -       |
    | IFUNRN | Storm-size infiltration switch (1) or constant (0)| -      |
    | SSI    | Initial surface storage                          | cm      |
    | SSMAX  | Maximum surface storage                          | cm      |
    | SMLIM  | Upper moisture limit of the top layer            | cm3/cm3 |
    | WAV    | Initial amount of water in the soil              | cm      |

    **State variables**

    | Name    | Description                                         | Unit    |
    |---------|-----------------------------------------------------|---------|
    | WTRAT   | Total water lost as transpiration                  | cm      |
    | EVST    | Total evaporation from the soil surface             | cm      |
    | EVWT    | Total evaporation from a water surface              | cm      |
    | TSR     | Total surface runoff                                | cm      |
    | RAINT   | Total rainfall                                      | cm      |
    | WDRT    | Water added to the root zone by deeper roots        | cm      |
    | TOTINF  | Total infiltration                                  | cm      |
    | TOTIRR  | Total effective irrigation                          | cm      |
    | SM      | Volumetric moisture content of each layer           | -       |
    | WC      | Water amount in each layer                          | cm      |
    | W       | Amount of water in the root zone                    | cm      |
    | WLOW    | Water between current roots and maximum root depth  | cm      |
    | WWLOW   | Water in the whole profile (W + WLOW)               | cm      |
    | WBOT    | Water below the maximum rootable depth              | cm      |
    | WAVUPP  | Plant-available water in the rooted zone            | cm      |
    | WAVLOW  | Plant-available water in the potential root zone    | cm      |
    | WAVBOT  | Plant-available water below maximum rooting depth   | cm      |
    | SS      | Surface storage                                     | cm      |
    | SM_MEAN | Mean water content in the rooted zone               | cm3/cm3 |
    | PERCT   | Total percolation from the rooted zone              | cm      |
    | LOSST   | Total water lost to deeper soil                     | cm      |

    **Rate variables**

    | Name       | Description                              | Unit   |
    |------------|------------------------------------------|--------|
    | Flow       | Flow from one layer to the next          | cm/day |
    | RIN        | Infiltration at the surface              | cm/day |
    | WTRALY     | Transpiration taken from each layer      | cm/day |
    | WTRA       | Total crop transpiration                 | cm/day |
    | EVS        | Soil evaporation                         | cm/day |
    | EVW        | Open-water evaporation                   | cm/day |
    | RIRR       | Irrigation                               | cm/day |
    | DWC        | Net change of water in each layer        | cm/day |
    | DRAINT     | Change of accumulated rainfall           | cm/day |
    | DSS        | Change of surface storage                | cm/day |
    | DTSR       | Surface runoff                           | cm/day |
    | BOTTOMFLOW | Flow at the bottom of the profile        | cm/day |

    **Gradient mapping (which parameters have a gradient):**

    | Output | Parameters influencing it                                      |
    |--------|----------------------------------------------------------------|
    | SM     | WAV, SMLIM, SSMAX, SSI, NOTINF, SMTAB, CONDTAB                 |
    | EVS    | WAV, SMLIM, NOTINF, SMTAB                                      |
    | Flow   | SMTAB, CONDTAB                                                 |

    [!NOTE]
    ``IFUNRN`` is a switch between two infiltration formulas. Inside a layer the
    rooted weight is linear in rooting depth. Crossing into another layer is a
    hard switch, so the gradient through that branch is zero. Layer thickness
    has no gradient path: ``float(layer.Thickness)`` builds a new tensor.
    """

    MaxFlowIter = 50
    TinyFlow = 0.001
    UpwardFlowLimit = 0.50

    # Declared so SimulationObject.__setattr__ accepts the assignment.
    soil_profile = None
    parameter_provider = None
    NINFTB = None

    class Parameters(TensorParamTemplate):
        IFUNRN = Tensor(-99.0)
        NOTINF = Tensor(-99.0)
        SSI = Tensor(-99.0)
        SSMAX = Tensor(-99.0)
        SMLIM = Tensor(-99.0)
        WAV = Tensor(-99.0)

    _LAYER_STATES = ["SM", "WC"]
    _LAYER_RATES = ["Flow", "WTRALY", "DWC"]

    class StateVariables(TensorStatesTemplate):
        WTRAT = Tensor(-99.0)
        EVST = Tensor(-99.0)
        EVWT = Tensor(-99.0)
        TSR = Tensor(-99.0)
        RAINT = Tensor(-99.0)
        WDRT = Tensor(-99.0)
        TOTINF = Tensor(-99.0)
        TOTIRR = Tensor(-99.0)
        CRT = Tensor(-99.0)
        SM = Tensor(-99.0)
        SM_MEAN = Tensor(-99.0)
        WC = Tensor(-99.0)
        W = Tensor(-99.0)
        WLOW = Tensor(-99.0)
        WWLOW = Tensor(-99.0)
        WBOT = Tensor(-99.0)
        WAVUPP = Tensor(-99.0)
        WAVLOW = Tensor(-99.0)
        WAVBOT = Tensor(-99.0)
        SS = Tensor(-99.0)
        BOTTOMFLOWT = Tensor(-99.0)
        DSOS = Tensor(0.0)

    class RateVariables(TensorRatesTemplate):
        Flow = Tensor(0.0)
        RIN = Tensor(0.0)
        WTRALY = Tensor(0.0)
        WTRA = Tensor(0.0)
        EVS = Tensor(0.0)
        EVW = Tensor(0.0)
        RIRR = Tensor(0.0)
        DWC = Tensor(0.0)
        DRAINT = Tensor(0.0)
        DSS = Tensor(0.0)
        DTSR = Tensor(0.0)
        BOTTOMFLOW = Tensor(0.0)
        RDSOS = Tensor(0.0)

    def initialize(self, day, kiosk, parvalues, shape=None):
        """Build the soil profile and the initial moisture distribution."""
        self._device = ComputeConfig.get_device()
        self._dtype = ComputeConfig.get_dtype()
        self.soil_profile = SoilProfile(parvalues)
        parvalues._soildata["soil_profile"] = self.soil_profile
        if self.soil_profile.GroundWater:
            raise NotImplementedError("Groundwater influence not yet implemented.")

        self._RDM = self.soil_profile.get_max_rootable_depth()
        self.soil_profile.validate_max_rooting_depth(self._RDM)
        self.params = self.Parameters(parvalues, shape=shape)
        # Kept so a newly started crop can read its maximum rooting depth.
        self.parameter_provider = parvalues
        self._default_RD = _as_tensor(10.0)
        self.soil_profile.determine_rooting_status(self._default_RD, self._RDM)
        self.NINFTB = Afgen([0.0, 0.0, 0.5, 0.0, 1.5, 1.0])

        sm, wc, totals = self._initial_moisture()
        n_layers = len(self.soil_profile)
        batch = self.params.shape
        flow = torch.zeros((n_layers + 1, *batch), dtype=self._dtype, device=self._device)
        self.states = self.StateVariables(
            kiosk,
            publish=["WC", "SM", "EVST", "DSOS"],
            do_not_broadcast=self._LAYER_STATES,
            WTRAT=0.0,
            EVST=0.0,
            EVWT=0.0,
            TSR=0.0,
            WDRT=0.0,
            TOTINF=0.0,
            TOTIRR=0.0,
            BOTTOMFLOWT=0.0,
            CRT=0.0,
            RAINT=0.0,
            WLOW=totals["WLOW"],
            W=totals["W"],
            WC=wc,
            SM=sm,
            SS=self.params.SSI,
            WWLOW=totals["W"] + totals["WLOW"],
            WBOT=0.0,
            SM_MEAN=totals["W"] / self._default_RD,
            WAVUPP=totals["WAVUPP"],
            WAVLOW=totals["WAVLOW"],
            WAVBOT=0.0,
            DSOS=0.0,
            shape=shape,
        )
        self._WCI = wc.sum(dim=0)
        self.rates = self.RateVariables(
            kiosk, publish=["RIN", "Flow", "EVS"], do_not_broadcast=self._LAYER_RATES, shape=shape
        )
        self.rates.Flow = flow
        self._RINold = _as_tensor(0.0)
        self._RIRR = _as_tensor(0.0)
        self._RAIN = _as_tensor(0.0)
        self._RDold = self._default_RD
        top = self.soil_profile[0]
        half_wet = top.SMW + 0.5 * (top.SMFCF - top.SMW)
        self._DSLR = torch.where(sm[0] <= half_wet, _as_tensor(5.0), _as_tensor(1.0))
        self._crop_ready = False

        self._connect_signal(self._on_CROP_START, signals.crop_start)
        self._connect_signal(self._on_CROP_FINISH, signals.crop_finish)
        self._connect_signal(self._on_IRRIGATE, signals.irrigate)
        # diffWOFOST builds the soil after AgroManager has already emitted
        # CROP_START, so apply the crop rooting depth here when it is known.
        if "RDMCR" in parvalues:
            self._setup_new_crop()

    def _initial_moisture(self):
        """Distribute initial available water (WAV) over the rooted profile.

        ``Wtop > 0`` is rooted, including a layer the root front only partly
        occupies. ``Wpot > 0`` with ``Wtop == 0`` is potentially rooted. The
        weights stay tensors, so batch members can root different layers and a
        partial layer keeps a gradient with respect to rooting depth.
        """
        params = self.params
        profile = self.soil_profile
        wav = params.WAV
        top_limit = wav.new_zeros(())
        low_limit = wav.new_zeros(())
        layer_capacity = []
        for layer in profile:
            rooted = layer.Wtop > 0
            potential = (layer.Wpot > 0) & ~rooted
            # Check whether SMLIM is within boundaries.
            sm_limit = torch.clamp(params.SMLIM, min=layer.SMW, max=layer.SM0)
            # Also if partly rooted, the total layer capacity counts in TOPLIM.
            # This means the water content of that layer is set as if it would be
            # completely rooted. This water will become available after a little
            # root growth and through numerical mixing each time step.
            top_capacity = torch.where(
                rooted, (sm_limit - layer.SMW) * layer.Thickness, wav.new_zeros(())
            )
            # Below the rooted zone the maximum is saturation (as for WLOW in the
            # one-layer model). Again the full layer capacity adds to LOWLIM.
            low_capacity = torch.where(
                potential, (layer.SM0 - layer.SMW) * layer.Thickness, wav.new_zeros(())
            )
            layer_capacity.append((rooted, potential, top_capacity, low_capacity))
            top_limit = top_limit + top_capacity
            low_limit = low_limit + low_capacity

        safe_top = torch.clamp(top_limit, min=1e-8)
        safe_low = torch.clamp(low_limit, min=1e-8)
        zeros = wav.new_zeros(())
        ones = wav.new_ones(())
        # No available water leaves both reductions at zero. Water that fits in
        # the rooted layers is scaled by WAV / TOPLIM. Any remainder fills the
        # potentially rooted layers. Water beyond both capacities fills them.
        top_reduction = torch.where(
            wav <= 0, zeros, torch.where(wav <= top_limit, wav / safe_top, ones)
        )
        low_reduction = torch.where(
            wav <= top_limit,
            zeros,
            torch.where(wav < top_limit + low_limit, (wav - top_limit) / safe_low, ones),
        )

        water = wav.new_zeros(())
        water_low = wav.new_zeros(())
        available_top = wav.new_zeros(())
        available_low = wav.new_zeros(())
        sm_layers = []
        wc_layers = []
        for layer, (rooted, potential, top_capacity, low_capacity) in zip(
            profile, layer_capacity, strict=True
        ):
            # Water assigned to a partly rooted layer may sit below the root front.
            # It becomes available through root growth.
            sm_rooted = layer.SMW + top_capacity * top_reduction / layer.Thickness
            sm_potential = layer.SMW + low_capacity * low_reduction / layer.Thickness
            sm_il = torch.where(rooted, sm_rooted, torch.where(potential, sm_potential, layer.SMW))
            sm_layers.append(sm_il)
            wc_layers.append(sm_il * layer.Thickness)
            water = water + sm_il * layer.Thickness * layer.Wtop
            water_low = water_low + sm_il * layer.Thickness * layer.Wpot
            available_top = available_top + (sm_il - layer.SMW) * layer.Thickness * layer.Wtop
            available_low = available_low + (sm_il - layer.SMW) * layer.Thickness * layer.Wpot
        sm = torch.stack(sm_layers, dim=0)
        wc = torch.stack(wc_layers, dim=0)
        totals = {
            "W": water,
            "WLOW": water_low,
            "WAVUPP": available_top,
            "WAVLOW": available_low,
        }
        return sm, wc, totals

    def calc_rates(self, day: datetime.date, drv):
        """Compute infiltration, layer flows and surface runoff for one day."""
        params = self.params
        states = self.states
        rates = self.rates
        kiosk = self.kiosk
        profile = self.soil_profile
        delt = 1.0
        rain = _as_tensor(drv.RAIN if hasattr(drv, "RAIN") else drv["RAIN"])

        # Rate of irrigation (RIRR) and rainfall kept for totalling in RAINT
        rates.RIRR = self._RIRR
        self._RIRR = _as_tensor(0.0)
        self._RAIN = rain

        # Crop transpiration and maximum evaporation rates.
        # Layered transpiration is published once any batch member has emerged.
        # Before that the kiosk has no layer-shaped TRALY, as in PCSE before
        # emergence: no transpiration, and evaporation at the weather potentials
        # because the canopy does not shade the soil.
        # A layer-shaped TRALY does not mean every member has emerged. A member
        # with DVS < 0 keeps that pre-emergence behaviour: WTRALY and WTRA are
        # zero, and EVWMX and EVSMX are the weather E0 and ES0.
        weather_evwmx = _as_tensor(drv.E0 if hasattr(drv, "E0") else drv["E0"])
        weather_evsmx = _as_tensor(drv.ES0 if hasattr(drv, "ES0") else drv["ES0"])
        layered_transpiration = kiosk["TRALY"] if "TRALY" in kiosk else None
        crop_has_layers = (
            isinstance(layered_transpiration, torch.Tensor)
            and layered_transpiration.ndim >= 1
            and layered_transpiration.shape[0] == len(profile)
        )
        if crop_has_layers:
            wtraly = _as_tensor(layered_transpiration)
            wtra = _as_tensor(kiosk["TRA"])
            evwmx = _as_tensor(kiosk["EVWMX"])
            evsmx = _as_tensor(kiosk["EVSMX"])
            if "DVS" in kiosk:
                emerged = _as_tensor(kiosk["DVS"]) >= 0.0
                lead = (1,) * (wtraly.ndim - emerged.ndim)
                emerged_layers = emerged.reshape(lead + emerged.shape)
                wtraly = torch.where(emerged_layers, wtraly, torch.zeros_like(wtraly))
                wtra = torch.where(emerged, wtra, torch.zeros_like(wtra))
                evwmx = torch.where(emerged, evwmx, weather_evwmx)
                evsmx = torch.where(emerged, evsmx, weather_evsmx)
        else:
            wtraly = torch.zeros_like(states.SM)
            wtra = _as_tensor(0.0)
            evwmx = weather_evwmx
            evsmx = weather_evsmx
        rates.WTRALY = wtraly
        rates.WTRA = wtra

        # Actual evaporation rates.
        # Infiltration of at least 1 cm on the previous day gives the maximum
        # soil evaporation. Otherwise evaporation depends on days since last rain.
        heavy_infiltration = self._RINold >= 1
        evaporative_demand = evsmx * (torch.sqrt(self._DSLR + 1) - torch.sqrt(self._DSLR))
        soil_evaporation = torch.minimum(evsmx, evaporative_demand + self._RINold)
        surface_water = states.SS > 1
        rates.EVW = torch.where(surface_water, evwmx, _as_tensor(0.0))
        rates.EVS = torch.where(
            surface_water, _as_tensor(0.0), torch.where(heavy_infiltration, evsmx, soil_evaporation)
        )
        self._DSLR = torch.where(
            surface_water,
            self._DSLR,
            torch.where(heavy_infiltration, _as_tensor(1.0), self._DSLR + 1),
        )

        # conductivities and Matric Flux Potentials for all layers
        pf, conductivity, matric_flux = self._hydraulic_state(states.SM)

        # Potentially infiltrating rainfall.
        # IFUNRN is 0 or 1 per batch element. torch.where keeps both formulas
        # defined when members disagree, matching the classic water balance.
        rin_fixed = (1.0 - params.NOTINF) * rain
        rin_storm = (1.0 - params.NOTINF * self.NINFTB(rain)) * rain
        rin_pre = torch.where(params.IFUNRN == 0, rin_fixed, rin_storm)
        # Second stage: add irrigation and surface storage. With storage present,
        # infiltration cannot exceed the surface conductivity.
        rin_pre = rin_pre + rates.RIRR + states.SS
        available = rin_pre + rates.RIRR - rates.EVW
        rin_pre = torch.where(
            states.SS > 0.1,
            torch.minimum(profile.SurfaceConductivity, available),
            rin_pre,
        )

        # Maximum flow at the top boundary of each layer
        flow_max = self._maximum_boundary_flow(
            states.WC, wtraly, pf, conductivity, matric_flux, delt
        )
        rates.RIN = torch.minimum(rin_pre, flow_max[0])
        evap_layer, rates.EVS = self._evaporation_by_layer(
            states.WC, wtraly, rates.EVS, rates.RIN, delt
        )
        flow, dwc = self._apply_flow_limits(
            states.WC, wtraly, flow_max, evap_layer, rates.RIN, delt
        )
        rates.Flow = flow
        rates.DWC = dwc
        rates.BOTTOMFLOW = flow[-1]

        # Water that cannot infiltrate may be stored on the surface. Rainfall
        # that does not infiltrate is assumed to reach that storage. Storage
        # cannot grow past SSMAX; the remainder is surface runoff. DRAINT is
        # the incoming rainfall rate.
        not_infiltrated = rain + rates.RIRR - rates.EVW - rates.RIN
        rates.DSS = torch.minimum(not_infiltrated, params.SSMAX - states.SS)
        rates.DTSR = not_infiltrated - rates.DSS
        rates.DRAINT = rain
        self._RINold = rates.RIN

        # Days since oxygen stress. A rooted layer at or above the air-filled
        # limit counts. The counter climbs to 4 and returns to zero on a day
        # without that condition. Evapotranspiration reads the state, which
        # still holds yesterday's value while this rate is being computed.
        oxygen = torch.zeros_like(states.DSOS, dtype=torch.bool)
        if "TRALY" in kiosk:
            for i, layer in enumerate(profile):
                air_limit = layer.SM0 - layer.CRAIRC
                rooted = layer.Wtop > 0
                oxygen = oxygen | ((states.SM[i] >= air_limit) & rooted)
        increase = torch.where(
            states.DSOS < 4, torch.ones_like(states.DSOS), torch.zeros_like(states.DSOS)
        )
        rates.RDSOS = torch.where(oxygen, increase, -states.DSOS)

    def integrate(self, day: datetime.date, delt=1.0):
        """Update layer moisture and the profile water totals."""
        states = self.states
        rates = self.rates
        profile = self.soil_profile
        wc = states.WC + rates.DWC * delt
        sm = torch.stack([wc[il] / layer.Thickness for il, layer in enumerate(profile)], dim=0)
        states.WC = wc
        states.SM = sm

        # total transpiration and evaporation
        states.WTRAT = states.WTRAT + rates.WTRA * delt
        states.EVWT = states.EVWT + rates.EVW * delt
        states.EVST = states.EVST + rates.EVS * delt

        # totals for rainfall, irrigation and infiltration
        states.RAINT = states.RAINT + self._RAIN
        states.TOTINF = states.TOTINF + rates.RIN * delt
        states.TOTIRR = states.TOTIRR + rates.RIRR * delt

        # surface storage and runoff
        states.SS = states.SS + rates.DSS * delt
        states.TSR = states.TSR + rates.DTSR * delt
        states.BOTTOMFLOWT = states.BOTTOMFLOWT + rates.BOTTOMFLOW * delt
        # No groundwater, so there is no capillary rise.
        states.CRT = _as_tensor(0.0)

        # Change of the root zone.
        rooting_depth = self._determine_rooting_depth()
        if torch.any(torch.abs(rooting_depth - self._RDold) > 0.001):
            profile.determine_rooting_status(rooting_depth, self._RDM)
        # Summary water for the rooted, potentially rooted and unrooted layers.
        water = sm.new_zeros(self.params.shape)
        water_low = torch.zeros_like(water)
        water_bottom = torch.zeros_like(water)
        available_top = torch.zeros_like(water)
        available_low = torch.zeros_like(water)
        available_bottom = torch.zeros_like(water)
        for il, layer in enumerate(profile):
            water = water + states.WC[il] * layer.Wtop
            water_low = water_low + states.WC[il] * layer.Wpot
            water_bottom = water_bottom + states.WC[il] * layer.Wund
            available_top = available_top + (states.WC[il] - layer.WCW) * layer.Wtop
            available_low = available_low + (states.WC[il] - layer.WCW) * layer.Wpot
            available_bottom = available_bottom + (states.WC[il] - layer.WCW) * layer.Wund
        states.W = water
        states.WLOW = water_low
        states.WWLOW = states.W + states.WLOW
        states.WBOT = water_bottom
        states.WAVUPP = available_top
        states.WAVLOW = available_low
        states.WAVBOT = available_bottom
        # Rooting depth for which these layer contents were determined.
        self._RDold = rooting_depth
        states.SM_MEAN = states.W / torch.clamp(rooting_depth, min=1e-6)
        states.DSOS = states.DSOS + rates.RDSOS * delt

    def finalize(self, day: datetime.date):
        """Check that the free-drainage water balance closes.

        The checksum is the change in surface storage and soil water, plus
        inflows from rain and irrigation, minus transpiration, evaporation,
        runoff and flow through the bottom of the profile.
        """
        states = self.states
        checksum = (
            self.params.SSI
            - states.SS
            + self._WCI
            - states.WC.sum(dim=0)
            + states.RAINT
            + states.TOTIRR
            - states.WTRAT
            - states.EVWT
            - states.EVST
            - states.TSR
            - states.BOTTOMFLOWT
        )
        if torch.any(torch.abs(checksum) > 0.0001):
            msg = f"Waterbalance not closing on {day} with checksum: {checksum}"
            raise exc.WaterBalanceError(msg)

    def _hydraulic_state(self, soil_moisture):
        n_layers = soil_moisture.shape[0]
        pf = []
        conductivity = []
        matric_flux = []
        for il, layer in enumerate(self.soil_profile):
            pf_il = layer.PFfromSM(soil_moisture[il])
            pf.append(pf_il)
            conductivity.append(10.0 ** layer.CONDfromPF(pf_il))
            matric_flux.append(layer.MFPfromPF(pf_il))
        return (
            (
                torch.stack(pf, dim=0),
                torch.stack(conductivity, dim=0),
                torch.stack(matric_flux, dim=0),
            )
            if n_layers
            else (soil_moisture, soil_moisture, soil_moisture)
        )

    def _maximum_boundary_flow(
        self, water_content, transpiration, pf, conductivity, matric_flux, delt
    ):
        """Maximum flow at the top boundary of each layer."""
        # maximum flow at Top Boundary of each layer
        # ------------------------------------------
        # DOWNWARD flows are calculated in two ways,
        # (1) a "dry flow" from the matric flux potentials
        # (2) a "wet flow" under the current layer conductivities and downward gravity.
        # Clearly, only the dry flow may be negative (=upward). The dry flow accounts for the large
        # gradient in potential under dry conditions (but neglects gravity). The wet flow takes into
        # account gravity only and will dominate under wet conditions. The maximum of the dry and
        # wet flow is taken as the downward flow, which is then further limited in order the prevent
        # (a) oversaturation and (b) water content to decrease below field capacity.
        #
        # UPWARD flow is just the dry flow when it is negative. In this case the
        # flow is limited to a certain fraction of what is required to get the
        # layers at equal potential, taking into account, however, the
        # contribution of an upward flow from further down. Hence, in case of
        # upward flow from the groundwater, this upward flow is propagated
        # upward if the suction gradient is sufficiently large.
        profile = self.soil_profile
        n_layers = len(profile)
        thickness = [layer.Thickness for layer in profile]
        flow_max = [None] * (n_layers + 1)
        # Bottom layer conductivity limits the flow. Below field capacity there
        # is no downward flow, so downward flow through the lower boundary can
        # be guessed from the conductivity at field capacity.
        flow_max[n_layers] = torch.maximum(profile[-1].CondFC, conductivity[-1])
        for il in reversed(range(n_layers)):
            # limiting DOWNWARD flow rate
            # == wet conditions: the soil conductivity is larger
            #    the soil conductivity is the flow rate for gravity only
            #    this limit is DOWNWARD only
            # == dry conditions: the MFP gradient
            #    the MFP gradient is larger for dry conditions
            #    allows SOME upward flow
            if il == 0:  # Top soil layer
                limit_wet = profile.SurfaceConductivity
                limit_dry = _as_tensor(0.0)
                equal_amount = _as_tensor(0.0)
            else:
                # the limit under wet conditions is a unit gradient
                limit_wet = (thickness[il - 1] + thickness[il]) / (
                    thickness[il - 1] / conductivity[il - 1] + thickness[il] / conductivity[il]
                )
                # compute dry flow given gradients in matric flux potential
                same_soil = profile[il - 1] == profile[il]
                if same_soil:
                    # Layers have the same properties: flow rates are estimated from
                    # the gradient in Matric Flux Potential.
                    limit_dry = (
                        2.0
                        * (matric_flux[il - 1] - matric_flux[il])
                        / (thickness[il - 1] + thickness[il])
                    )
                    mean_moisture = (water_content[il - 1] + water_content[il]) / (
                        thickness[il - 1] + thickness[il]
                    )
                    equal_amount = water_content[il - 1] - thickness[il - 1] * mean_moisture
                else:
                    # iterative search to PF at layer boundary (by bisection)
                    limit_dry = self._bisect_boundary_flow(
                        profile[il - 1],
                        profile[il],
                        pf[il - 1],
                        pf[il],
                        matric_flux[il - 1],
                        matric_flux[il],
                        thickness[il - 1],
                        thickness[il],
                    )
                    equal_amount = self._bisect_equal_potential(
                        profile[il - 1],
                        profile[il],
                        water_content[il - 1],
                        water_content[il],
                        thickness[il - 1],
                        thickness[il],
                    )
            upward = limit_dry < 0
            flow_up = torch.maximum(limit_dry, equal_amount * self.UpwardFlowLimit)
            field_capacity = profile[il - 1].WCFC if il > 0 else flow_up
            target_limit = (
                transpiration[il - 1] + field_capacity - water_content[il - 1] / delt
                if il > 0
                else flow_up
            )
            dry_target = target_limit > 0 if il > 0 else upward
            flow_up = torch.where(
                dry_target if il > 0 else upward,
                torch.maximum(flow_up, -target_limit) if il > 0 else flow_up,
                flow_up,
            )
            # Upward flow cannot empty the source layer.
            flow_up = torch.maximum(
                flow_up, flow_max[il + 1] + transpiration[il] - water_content[il] / delt
            )
            reject_upward = upward & ~dry_target if il > 0 else upward & False
            # Downward rate: the larger of the dry and wet limits. The wet limit
            # is always positive.
            flow_down_max = torch.maximum(limit_dry, limit_wet)
            saturation_limit = (
                flow_max[il + 1] + (profile[il].WC0 - water_content[il]) / delt + transpiration[il]
            )
            downward = torch.minimum(flow_down_max, saturation_limit)
            use_upward = (
                upward & ~reject_upward if il > 0 else torch.zeros_like(upward, dtype=torch.bool)
            )
            if il == 0:
                use_upward = torch.zeros_like(limit_wet, dtype=torch.bool)
            flow_max[il] = torch.where(use_upward, flow_up, downward)
        return flow_max

    def _bisect_boundary_flow(
        self,
        layer_above,
        layer_below,
        pf_above,
        pf_below,
        mfp_above,
        mfp_below,
        thickness_above,
        thickness_below,
    ):
        """Find the pF at the interface of two different soils by bisection.

        The search stops when the interval is within ``TinyFlow``, or after
        ``MaxFlowIter`` steps. The iteration count itself is not a result.
        """
        bound_above = pf_above
        bound_below = pf_below
        flow_above = mfp_above
        flow_below = mfp_below
        for _ in range(self.MaxFlowIter):
            midpoint = (bound_above + bound_below) / 2.0
            flow_above = 2.0 * (mfp_above - layer_above.MFPfromPF(midpoint)) / thickness_above
            flow_below = 2.0 * (-mfp_below + layer_below.MFPfromPF(midpoint)) / thickness_below
            converged = torch.abs(flow_above - flow_below) < self.TinyFlow
            shift_toward_above = torch.abs(flow_above) > torch.abs(flow_below)
            shift_toward_below = torch.abs(flow_above) < torch.abs(flow_below)
            bound_below = torch.where(converged | ~shift_toward_above, bound_below, midpoint)
            bound_above = torch.where(converged | ~shift_toward_below, bound_above, midpoint)
        return (flow_above + flow_below) / 2.0

    def _bisect_equal_potential(
        self,
        layer_above,
        layer_below,
        water_above,
        water_below,
        thickness_above,
        thickness_below,
    ):
        """Water amount that would put two neighbouring layers at equal potential.

        PCSE evaluates ``SMfromPF`` at a moisture content here. That call is
        kept so the port matches the PCSE Python implementation.
        """
        low = -water_below
        high = torch.zeros_like(water_below)
        amount = (low + high) / 2.0
        for _ in range(self.MaxFlowIter):
            amount = (low + high) / 2.0
            moisture_above = (water_above - amount) / thickness_above
            moisture_below = (water_below + amount) / thickness_below
            pf_above = layer_above.SMfromPF(moisture_above)
            pf_below = layer_below.SMfromPF(moisture_below)
            converged = torch.abs(low - high) < self.TinyFlow
            high = torch.where(converged, high, torch.where(pf_above > pf_below, amount, high))
            low = torch.where(converged, low, torch.where(pf_above > pf_below, low, amount))
        return amount

    def _evaporation_by_layer(self, water_content, transpiration, evaporation, infiltration, delt):
        """Share soil evaporation over the layers, allowing upward flow in a drought.

        Evaporation is reduced when the whole profile is too dry to supply it.
        There is no evaporative flow through the lower boundary of the profile.
        """
        remaining = evaporation
        taken = []
        for il, layer in enumerate(self.soil_profile):
            if il == 0:
                take = torch.minimum(
                    evaporation,
                    (water_content[il] - layer.WCW) / delt + infiltration - transpiration[il],
                )
            else:
                available = torch.clamp(
                    (water_content[il] - layer.WCW) / delt - transpiration[il], min=0.0
                )
                take = torch.minimum(available, torch.clamp(remaining, min=0.0))
            remaining = remaining - take if il else evaporation - take
            taken.append(take)
        profile_take = torch.stack(taken, dim=0)
        reduced = evaporation - torch.clamp(remaining, min=0.0)
        return profile_take, reduced

    def _apply_flow_limits(
        self, water_content, transpiration, flow_max, evaporation_layer, infiltration, delt
    ):
        """Limit downward flow so a layer does not fall below field capacity.

        A negative, upward flow is left unchanged. Only water in excess of field
        capacity can drain to the layer below.
        """
        n_layers = len(self.soil_profile)
        evap_flow = [None] * (n_layers + 1)
        evap_flow[0] = self.rates.EVS
        for il in range(1, n_layers):
            evap_flow[il] = evap_flow[il - 1] - evaporation_layer[il - 1]
        evap_flow[n_layers] = _as_tensor(0.0)

        flow = [None] * (n_layers + 1)
        dwc = [None] * n_layers
        flow[0] = infiltration - evap_flow[0]
        for il, layer in enumerate(self.soil_profile):
            maximum_loss = (water_content[il] - layer.WCFC) / delt
            excess = torch.clamp(maximum_loss + flow[il] - transpiration[il], min=0.0)
            flow[il + 1] = torch.minimum(flow_max[il + 1], excess - evap_flow[il + 1])
            dwc[il] = flow[il] - flow[il + 1] - transpiration[il]
        return torch.stack(flow, dim=0), torch.stack(dwc, dim=0)

    def _determine_rooting_depth(self):
        """Use the published rooting depth, or hold the default before the crop has one."""
        if "RD" in self.kiosk:
            return self.kiosk["RD"]
        # Hold RD at the default value.
        return self._default_RD

    def _on_CROP_START(self):
        self._crop_ready = True

    def _on_CROP_FINISH(self):
        return

    def _on_IRRIGATE(self, amount, efficiency):
        self._RIRR = _as_tensor(amount) * _as_tensor(efficiency)

    def _setup_new_crop(self):
        """Read the crop maximum rooting depth and refresh the rooted-layer weights.

        ``RDMCR`` is checked against the layer boundaries so the summary
        water-balance states use the correct rooted layers.
        """
        self._RDM = _as_tensor(self.parameter_provider["RDMCR"])
        self.soil_profile.validate_max_rooting_depth(self._RDM)
        self.soil_profile.determine_rooting_status(self._default_RD, self._RDM)

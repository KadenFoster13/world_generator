"""How a world's climate changes over the span of history.

Times are in simulation years: year 0 corresponds to about 10,000 BCE (the end of the
last ice age), year 10,000 to about 1 CE and year 12,000 to about 2000 CE.

The broad shape follows Earth's Holocene: a cold start, abrupt warming, a warm peak
around 6000-4000 BCE, slow cooling, and medieval-warm / little-ice-age swings. The
early-Holocene summer monsoon is stronger in the northern subtropics until ~3000 BCE
(the "green Sahara": see MONSOON). On top
of that, each world gets its own regional swings, megadroughts and volcanic winters,
all deterministic from the world seed. Warming from industry is not included: that is
the history simulator's job.

    history = ClimateHistory(world)
    state = history.at(5000)      # temperature offset and rainfall factor per cell
"""
from dataclasses import dataclass

import numpy as np

from .noise import Perlin3, fbm

# Global mean temperature change from the world's present-day climate, C.
GLOBAL_TEMPERATURE = (
    (-12000, -5.0), (-1500, -4.0), (0, -2.0), (250, -1.8), (350, -0.6), (2000, -0.2),
    (4000, 0.4), (6000, 0.4), (8000, 0.1), (10000, 0.05), (10900, 0.15), (11250, 0.1),
    (11400, -0.15), (11600, -0.35), (11850, -0.3), (11950, 0.0), (10 ** 6, 0.0),
)
# Sea level relative to today, m (ice sheets melting after the ice age).
SEA_LEVEL = (
    (-12000, -120), (-3000, -95), (0, -55), (1000, -45), (2000, -35), (3000, -25),
    (4000, -15), (5000, -6), (6000, -2), (7000, 0), (10 ** 6, 0),
)
# The early-Holocene monsoon: with the Earth nearest the sun in the northern summer (the
# precession cycle), northern summers were hotter and the summer monsoon reached far into
# the subtropics. The Sahara had lakes, rivers and grassland (the African Humid Period,
# ~9500-3500 BCE), and Arabia and the Thar were wetter; it ended over a few centuries around
# 3500-3000 BCE as the orbit moved on. Extra rain (mm a year) at the band's peak, by year.
MONSOON = (
    (-12000, 0.0), (-500, 0.0), (500, 0.6), (1500, 1.0), (5000, 1.0), (6000, 0.6),
    (6800, 0.15), (7300, 0.0), (10 ** 6, 0.0),
)
MONSOON_PEAK_MM = 400.0   # most extra rain a year, at ~19 degrees north
MONSOON_LAT = 19.0        # centre of the band, degrees north
MONSOON_WIDTH = 6.5       # its width (Gaussian), degrees

# Abrupt events shared by the whole northern hemisphere (Earth's dates; every world follows
# Earth's Holocene timeline): (start, end, cooling C, rainfall factor, latitude band).
# The 8.2 ka event: a glacial lake (Agassiz) drained into the Atlantic, ~6200 BCE, ~150 years
# colder and drier (Near Eastern sites abandoned, farmers dispersing into Europe). The 4.2 ka
# event: a megadrought ~2200-1900 BCE from the Mediterranean to China (the fall of Akkad,
# the end of Egypt's Old Kingdom with low Nile floods, the Indus cities' decline, the
# Longshan towns' collapse). Rain falls to the factor inside the band, ramping in and out
# over EVENT_RAMP years; floods (fed by rain upstream) fall with it.
EVENTS = (
    (3750, 3900, 1.5, 0.8, (20.0, 45.0)),
    (7800, 8100, 0.3, 0.7, (20.0, 45.0)),
)
EVENT_RAMP = 30.0

PATTERNS = 4             # independent regional patterns of warm/cold and wet/dry
# How far rain swings over decades to centuries (standard deviation of the log of the rain
# factor), by how dry the land is: rain varies little from one generation to the next where
# it is plentiful (England's 30-year means stay within ~5%) and much more where it is short
# (the Sahel's 1970s-80s were 25-30% drier than its 1950s). Full RAIN_SWING_ARID at rain of
# RAIN_SWING_ARID_AT of evaporation or less, RAIN_SWING_HUMID at rain equal to it or more.
RAIN_SWING_HUMID = 0.05
RAIN_SWING_ARID = 0.18
RAIN_SWING_ARID_AT = 0.3
DROUGHTS_PER_1000_YEARS = 3.0
VOLCANIC_WINTERS_PER_1000_YEARS = 8.0


def sea_level_m(year):
    """Sea level relative to today in simulation year `year`."""
    years, levels = zip(*SEA_LEVEL)
    return float(np.interp(year, years, levels))


@dataclass
class ClimateState:
    year: float
    global_temperature_c: float   # change in global mean temperature
    temperature_offset_c: np.ndarray  # change per cell, add to world.temperature_c
    precip_factor: np.ndarray     # multiply world.precip_mm by this
    sea_level_m: float
    extra_rain_mm: np.ndarray     # rain added this year, mm (the early-Holocene monsoon)
    flood_factor: np.ndarray      # river floods this year x (abrupt droughts: low floods)
    droughts: list                # (start, end, lat, lon, radius_km, severity) active this year
    volcanic: float               # cooling from volcanic eruptions this year, C


class ClimateHistory:
    """The climate timeline for one world (works on a whole-globe world or a region)."""

    def __init__(self, world, start=-12000, end=20000):
        grid = world.grid
        seed = world.cfg.seed
        rng = np.random.default_rng((seed, 9001))
        xyz = grid.xyz
        self.lat = grid.lat
        sin_lat = np.sin(np.radians(np.abs(self.lat)))
        self.polar_amplification = (1 + 1.5 * sin_lat ** 2).astype(np.float32)

        def pattern(k, freq):
            f = fbm(Perlin3(seed * 7919 + 900001 + k * 104729), xyz, freq, 3)
            return ((f - f.mean()) / max(float(f.std()), 1e-6)).astype(np.float32)

        self.temp_patterns = [pattern(k, rng.uniform(1.2, 3.0)) for k in range(PATTERNS)]
        self.rain_patterns = [pattern(k + 50, rng.uniform(1.2, 3.0)) for k in range(PATTERNS)]
        # Each pattern rises and falls with a few overlapping cycles of 40-800 years.
        self.cycles = [[(np.exp(rng.uniform(np.log(40), np.log(800))), rng.uniform(0.2, 1.0),
                         rng.uniform(0, 2 * np.pi)) for _ in range(4)] for _ in range(2 * PATTERNS)]
        self.global_cycles = [(np.exp(rng.uniform(np.log(60), np.log(1000))), rng.uniform(0.05, 0.15),
                               rng.uniform(0, 2 * np.pi)) for _ in range(3)]
        # Rain's swings scaled cell by cell to the size its dryness gives (RAIN_SWING_*): the
        # summed patterns' spread over time at each cell (the cycles' sines are independent)
        # brought to the target, so no place is left without swings by where the patterns
        # happen to cross zero, and humid lands swing less than dry ones.
        var = np.array([sum((a / 2) ** 2 / 2 for _, a, _ in self.cycles[k + PATTERNS]) for k in range(PATTERNS)],
                       np.float32)
        spread = np.sqrt(np.tensordot(var, np.stack(self.rain_patterns) ** 2, axes=1))
        evaporation = world.cfg.evaporation_per_degree_mm * np.maximum(world.temperature_c, 1.0)
        wetness = world.precip_mm / evaporation
        dry = np.clip((1 - wetness) / (1 - RAIN_SWING_ARID_AT), 0, 1)
        target = RAIN_SWING_HUMID + (RAIN_SWING_ARID - RAIN_SWING_HUMID) * dry
        self.rain_scale = (target / np.maximum(spread, 1e-6)).astype(np.float32)

        span = end - start
        land = np.flatnonzero((~world.ocean).ravel())
        self.droughts = []
        for _ in range(rng.poisson(DROUGHTS_PER_1000_YEARS * span / 1000)):
            year = rng.uniform(start, end)
            cell = land[rng.integers(len(land))] if len(land) else 0
            self.droughts.append((year, year + rng.uniform(20, 300), float(grid.lat.ravel()[cell]),
                                  float(grid.lon.ravel()[cell]), rng.uniform(800, 2500), rng.uniform(0.2, 0.5)))
        self.droughts.sort()
        self.volcanic = sorted((rng.uniform(start, end), rng.uniform(2, 6), rng.uniform(0.3, 1.5))
                               for _ in range(rng.poisson(VOLCANIC_WINTERS_PER_1000_YEARS * span / 1000)))
        self._xyz = np.stack(xyz, axis=-1)
        lat = np.asarray(grid.lat, np.float32)
        self.event_bands = [np.clip(np.minimum((lat - lo) / 5 + 1, (hi - lat) / 5 + 1), 0, 1).astype(np.float32)
                            for _, _, _, _, (lo, hi) in EVENTS]
        self.north = np.clip(lat / 30, 0, 1).astype(np.float32)
        self.monsoon_band = np.where(world.ocean, 0.0, MONSOON_PEAK_MM * np.exp(
            -((lat - MONSOON_LAT) / MONSOON_WIDTH) ** 2)).astype(np.float32)

    # --------------------------------------------------------------- queries
    def global_temperature(self, year):
        years, temps = zip(*GLOBAL_TEMPERATURE)
        t = float(np.interp(year, years, temps))
        t += sum(a * np.sin(2 * np.pi * year / p + ph) for p, a, ph in self.global_cycles)
        return t - self.volcanic_cooling(year)

    def event_strength(self, k, year):
        """How strongly abrupt event k is under way in `year` (0..1)."""
        start, end = EVENTS[k][0], EVENTS[k][1]
        return float(np.clip(min((year - start) / EVENT_RAMP, (end - year) / EVENT_RAMP), 0, 1))

    def monsoon(self, year):
        """Strength of the early-Holocene monsoon in `year` (0..1)."""
        years, values = zip(*MONSOON)
        return float(np.interp(year, years, values))

    def volcanic_cooling(self, year):
        cooling = 0.0
        for start, duration, strength in self.volcanic:
            if start <= year < start + duration:
                cooling = max(cooling, strength * (1 - (year - start) / duration))
        return cooling

    def _weight(self, k, year):
        return sum(a * np.sin(2 * np.pi * year / p + ph) for p, a, ph in self.cycles[k]) / 2

    def _drought_shape(self, lat, lon, radius_km):
        """How strongly a drought centred at (lat, lon) reaches each cell (0..1); worked out
        once per drought, as a drought's place and size don't change while it lasts."""
        cache = self.__dict__.setdefault("_drought_shapes", {})
        key = (lat, lon, radius_km)
        if key not in cache:
            if len(cache) > 64:
                cache.clear()
            la, lo = np.radians(lat), np.radians(lon)
            centre = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
            dist_km = np.linalg.norm(self._xyz - centre, axis=-1) * 6371.0
            cache[key] = np.exp(-(dist_km / radius_km) ** 2)
        return cache[key]

    def at(self, year):
        """The climate in simulation year `year`."""
        g = self.global_temperature(year)
        # The regional patterns, each rising and falling with its own cycles, summed in one
        # weighted pass (a warmer world is also a little wetter).
        if not hasattr(self, "_temp_stack"):
            self._temp_stack = np.stack(self.temp_patterns).reshape(PATTERNS, -1)
            self._rain_stack = np.stack(self.rain_patterns).reshape(PATTERNS, -1)
        shape = self.polar_amplification.shape
        wt = np.array([0.5 * self._weight(k, year) for k in range(PATTERNS)], np.float32)
        wr = np.array([self._weight(k + PATTERNS, year) for k in range(PATTERNS)], np.float32)
        temp = g * self.polar_amplification + (wt @ self._temp_stack).reshape(shape)
        precip = np.exp((wr @ self._rain_stack).reshape(shape) * self.rain_scale + np.float32(0.03 * g))
        flood = np.ones(shape, np.float32)
        for k, (_, _, cooling, rain, _) in enumerate(EVENTS):
            w = self.event_strength(k, year)
            if w > 0:
                temp = temp - cooling * w * self.north * self.polar_amplification
                cut = 1 - (1 - rain) * w * self.event_bands[k]
                precip = precip * cut
                flood = flood * cut
        active = [d for d in self.droughts if d[0] <= year < d[1]]
        for start, end, lat, lon, radius_km, severity in active:
            ramp = min(1.0, (year - start) / 15, (end - year) / 15)   # builds up and fades
            precip = precip * (1 - severity * ramp * self._drought_shape(lat, lon, radius_km))
        return ClimateState(year=year, global_temperature_c=g, temperature_offset_c=temp.astype(np.float32),
                            precip_factor=precip.astype(np.float32), sea_level_m=sea_level_m(year),
                            extra_rain_mm=(self.monsoon(year) * self.monsoon_band).astype(np.float32),
                            flood_factor=flood,
                            droughts=active, volcanic=self.volcanic_cooling(year))

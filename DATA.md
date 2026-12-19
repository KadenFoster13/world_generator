# World data reference

Data version 2. Generated from `worldgen/export.py` (`python -m worldgen.export --docs > DATA.md`).

Every field is an array with one value per map cell (rows north to south, columns
west to east starting at 180W), available as `world.<name>` and in files written by
`save_world`. Cells are about 50 km across at the equator on an 800 px world.

| Field | Units | Meaning |
|---|---|---|
| `lat` | degrees | latitude of the cell centre (+ north) |
| `lon` | degrees | longitude of the cell centre (-180..180) |
| `elevation_m` | m | height above (+) or depth below (-) sea level |
| `ocean` | bool | sea |
| `slope_m_per_km` | m/km | steepness of the land (0 on water) |
| `plate` | id | tectonic plate the cell sits on |
| `temperature_c` | C | mean annual temperature |
| `warmest_month_c` | C | mean temperature of the warmest month |
| `coldest_month_c` | C | mean temperature of the coldest month |
| `precip_mm` | mm/yr | annual precipitation |
| `wettest_month_mm` | mm | rain in the wettest month |
| `driest_month_mm` | mm | rain in the driest month |
| `rain_seasonality` | 0..1 | 0 = rain all year, 1 = all rain in one season |
| `winter_rain` | 0..1 | share of the rain in the colder half of the year: high on Mediterranean-type coasts (dry summers), low in monsoon lands (1.6.12) |
| `open_land` | 0..1 | share of the ground in grass rather than trees because the rain falls short of what forest needs (`biome`'s forest-rain line): the forest-steppe belt, all grass at `open_land_full` (0.85) times the need, half at the need, none at 1.15 times; 1 in Earth's fire-kept grasslands; dryness only (tundra and marsh not counted), 1.19.0 |
| `flood_summer` | 0..1 | share of the water passing a cell that fell in the warm half of the year upstream: when its river floods. The Nile (Ethiopian summer monsoon) ~0.8+, a late-summer flood after the harvest; the Tigris and Euphrates (Anatolian winter rain and snow) low, a spring flood with the crops in the field (1.6.18). From 1.9.1 each pixel takes the timing of the biggest river within 3 pixels, so a floodplain and delta share their river's flood |
| `warm_months` | months | months warmer than 5 C |
| `growing_months` | months | months both warm (>5 C) and wet (>40 mm) enough for crops without irrigation |
| `biome` | index | index into metadata['biomes']; on Earth, the humid grasslands fire and grazing kept open (the prairie and the Pampas: `earth_data.GRASSLANDS`) are grassland, 1.6.9; elsewhere temperate land under the forest-rain line is grassland, the line rising with summer heat and falling where rain comes in a mild winter (`forest_rain_mm`, `forest_rain_per_summer_c`), 1.18.0 |
| `lake` | bool | lake surface |
| `salt_flat` | bool | dry lake bed |
| `lake_level_m` | m | water surface height where there's a lake (NaN elsewhere) |
| `discharge_m3s` | m3/s | water draining through the cell (rivers themselves are on edges); from 1.11 a river loses what evaporates from the land it floods and from lakes beyond the rain (`open_water_evaporation` 1.3 x what crops could use, `flood_wet_share` 1.0 of the floodplain its flow makes), so rivers through hot, dry country shrink (Earth: the Niger and Indus ~1x their gauges, the Nile at Aswan 3.1x -> 1.6x) |
| `catchment_km2` | km2 | land area draining through the cell |
| `receiver` | flat index | cell this cell drains into (row * width + col); -1 = none; on Earth, river heads on divides narrower than a cell drain along curated paths inland (`earth_data.RIVER_HEADS`: the Western Ghats' Kaveri, Krishna, Godavari and Tungabhadra, 1.15.0; and rivers the coarse relief sent to the wrong sea, along their real courses: the Danube, Inn, Rhine, Moselle, Meuse, Seine, Marne, Oise, Rhone and Saone, the Jinsha, Lancang and Salween, the West River, the lower Sao Francisco and Magdalena, 1.16.0) |
| `river` | bool | a river big enough to show when zoomed out drains through this cell |
| `stream` | bool | enough catchment to count as a river at all |
| `river_flow_east` | m3/s | river along the edge to the east neighbour (0 = none) |
| `river_flow_south` | m3/s | river along the edge to the south neighbour (0 = none) |
| `river_dry_flow_east` | m3/s | dry-season flow of that river |
| `river_dry_flow_south` | m3/s | dry-season flow of that river |
| `river_slope_east` | m/km | how steeply that river falls (rapids above rapids_min_slope_m_per_km) |
| `river_slope_south` | m/km | how steeply that river falls |
| `soil_fertility` | 0..1 | natural soil quality (biome, floodplains, volcanic soil, slope); a floodplain's silt raises it toward 0.85: the whole cell in deserts, the flooded share in humid basins (1.6.5); cold temperate forest soils are leached (podzols: -0.35 at 4 C and below, 1.6.5); hot, wet lowland soils are leached too (oxisols and ultisols: up to 0.6 of the way to 0.25 from 18-24 C and 900-1,500 mm, 1.6.10); on Earth, real soil regions blend in (`earth_data.SOILS`: poor shields and tropical uplands, rich black earths, loess and volcanic soils, 1.6.6; Japan's volcanic ash and alluvium, 1.6.8; the central Andean valleys and the Titicaca basin, poor caatinga and Chaco soils, 1.6.10; all of Java, Bali and Lombok volcanic, 1.6.11; the lower Ganges and the Bengal delta alluvial, 1.10.1; south India's red soils middling and its Kaveri, Krishna and Godavari deltas alluvial, Sri Lanka's dry zone middling, 1.10.2; the Fertile Crescent's dry-farming belt (the Hauran, the Ghouta of Damascus, north Syria, the Jazira, the Konya plain) rich, 1.13.0; Iran's river oases (Isfahan, Marvdasht, Sistan) alluvial, 1.13.1; coastal Odisha's deltas, Kerala and Sri Lanka's wet zone, 1.16.0; the north German and Polish plains, the Iberian meseta, southwest Australia, the Murray-Darling and Madagascar's highlands poorer, the central European loess belt, the Punjab, the Red River and Pearl deltas, central Luzon, the Lake Victoria basin, the Kenya highlands and California's Central Valley richer, 1.17.0) |
| `arable` | 0..1 | suitability for farming (fertility, slope, growing season, water); rain in the cool half of the year counts up to 1 + `winter_rain_worth` (0.6) times, fully at 80% winter rain (1.13.0), and only where the coldest month is mild (none at `winter_rain_cold_c` -3 C, all at `winter_rain_mild_c` 3 C; 1.13.2) |
| `fresh_water` | 0..1 | access to fresh water (rivers, lakes, rainfall) |
| `floodplain` | 0..1 | flat land a big river floods every year: farmable on the receding flood without rain or canals (1.4); on Earth, narrow valleys the coarse map takes for broad basins keep only a strip (`earth_data.VALLEYS`: the Nile through Nubia, the Blue Nile and the Gezira, the Senegal's middle valley; 1.22) and great swamps lose theirs (`earth_data.SWAMPS`) |
| `irrigable` | 0..1 | land canals could water from a river or lake; includes floodplain (1.4); on Earth, oases watered by rivers and springs too small for the grid (`earth_data.OASES`: Damascus, the Orontes valley and the Ghab, the Jordan valley, Aleppo, 1.13.0; Isfahan, the Marvdasht plain, Sistan, 1.13.1) |
| `volcanic_soil` | 0..1 | young volcanic soil, renewed by fresh ash as a floodplain is by silt: generated worlds from island arcs, coastal collision ranges and hotspots; Earth from its real volcanic soils (`earth_data.VOLCANIC_SOILS`: Java and Bali, Sumatra and Luzon, the Trans-Mexican belt and Central America, Ecuador, Ethiopia, Rwanda, Cameroon, Kyushu and Kanto, Campania, Hawaii, New Zealand), 1.9 |
| `strait_km` | km | width of a sea strait narrower than a cell that runs through this land cell (0 elsewhere): ships sail through it and people cross it as they would a great river; Earth from `earth_data.STRAITS` (the Bosporus, the Dardanelles, Gibraltar, Bab-el-Mandeb), 0 on generated worlds for now, 1.9.2 |
| `timber` | 0..1 | usable wood |
| `ore` | 0..1 | likelihood of metal ores (mountain belts, active or ancient) |
| `salt` | 0..1 | salt from dry lake beds and coastal salt pans |
| `fish` | 0..1 | fishing: from the shallow shelf, plus how rich the sea is (upwelling and cold currents; Earth from `earth_data.RICH_SEAS` and `POOR_SEAS`, generated worlds from the upwelling of subtropical west coasts), and lakeshores (1.10) |
| `coastal` | bool | land cell next to the sea |
| `dist_to_coast_km` | km | distance to the coastline (land: to sea; sea: to land) |
| `harbour` | 0..1 | natural harbour quality: sheltered water and river mouths (coastal cells) |
| `wetland` | 0..1 | waterlogged ground (marsh, swamp, bog); cells above wetland_threshold get the Wetland biome; on Earth the great swamps and flooded grasslands are raised (`earth_data.SWAMPS`: the Sudd and Machar marshes, the Pantanal, the Ibera, the Parana delta, the Apure llanos, Lake Chad's floodplains; 1.22) |
| `permafrost` | 0..1 | permanently frozen ground (0 = none, 1 = deep continuous permafrost) |
| `species_suitability` | 0..1 (species, rows, cols) | how well each wild species in metadata['species'] could live in the cell |
| `species_native` | bool (species, rows, cols) | the species lives wild here at the start of history (year 0); the same ranges at any map width |
| `copper` | 0..1 | copper deposits (mountain belts, volcanic arcs) |
| `tin` | 0..1 | tin deposits (rare; old and active mountain belts) |
| `iron` | 0..1 | iron ore (common; also bog iron in wetlands) |
| `gold` | 0..1 | gold deposits |
| `silver` | 0..1 | silver deposits; on Earth, curated sources (`earth_data`: Laurion, Cartagena, Potosi ...; Rio Tinto and the Taurus, 1.13.3) |
| `coal` | 0..1 | coal (lowland basins beside mountain belts) |
| `oil` | 0..1 | oil (sedimentary basins and continental shelves; may be under shallow sea) |
| `saltpeter` | 0..1 | natural saltpeter (hot deserts); needed for gunpowder |
| `malaria` | 0..1 | malaria-type disease risk (hot, wet, low ground; the deadly kind needs a mean year of 12-21 C and up, so Japan, Korea and the Po valley are mild, 1.6.5) |
| `tsetse` | 0..1 | tsetse-fly zone, deadly to cattle and horses (hot woodland savanna; on Earth, Africa only, 1.6.5) |
| `wind_east` | m/s | prevailing wind over the sea, toward the east (negative = toward the west) |
| `wind_north` | m/s | prevailing wind over the sea, toward the north |
| `current_east` | m/s | surface ocean current, toward the east |
| `current_north` | m/s | surface ocean current, toward the north |
| `glacial_land` | bool | sea today but dry land at the height of the last ice age (land bridges) |
| `glacial_ice` | bool | under ice sheets at the height of the last ice age |
| `movement_cost` | x | effort to cross the cell on foot, 1 = flat grassland (inf on water); river crossings are extra, see the river edge fields |

## Rivers on edges

River edges: rivers run along the edges between cells, so they can be borders and
must be crossed. Derived facts (see worldgen.hydrology.edge_properties):
width_m ~ 7 * sqrt(flow), depth_m ~ 0.27 * flow^0.39,
fordable = dry-season riffle depth (half the typical depth) < ford_max_depth_m,
navigable = depth >= navigable_min_depth_m and no rapids,
rapids = slope >= rapids_min_slope_m_per_km.

## Biomes

0. Deep ocean
1. Shallow sea
2. Sea ice
3. Ice sheet
4. Tundra
5. Boreal forest
6. Grassland
7. Temperate forest
8. Temperate rainforest
9. Desert
10. Scrubland
11. Savanna
12. Tropical dry forest
13. Tropical rainforest
14. Alpine
15. Lake
16. Salt flat
17. Glacier
18. Wetland

## Wild species

Index into the first axis of `species_suitability` and `species_native`.

| # | Species | Kind | Uses | Domestication difficulty | Tending years | Wild use | Food value |
|---|---|---|---|---|---|---|---|
| 0 | wild grain (wheat/barley-like) (`temperate_grain`) | crop | food, fodder | 1.0 | 0 | 1 | 1.0 |
| 1 | hardy grain (rye/oat-like) (`cold_grain`) | crop | food, fodder | 1.4 | 2000 | 0.3 | 0.8 |
| 2 | wetland grain (rice-like) (`wet_grain`) | crop | food | 1.5 | 1200 | 0.6 | 1.2 |
| 3 | dry grain (millet/sorghum-like) (`tropical_grain`) | crop | food, fodder | 1.1 | 3500 | 0.6 | 0.8 |
| 4 | big grain, slow to tame (maize-like) (`slow_grain`) | crop | food, fodder | 2.0 | 500 | 0.2 | 1.5 |
| 5 | pulses (bean/lentil-like) (`legume`) | crop | food | 1.0 | 0 | 0.4 | 0.7 |
| 6 | highland tuber (potato-like) (`highland_tuber`) | crop | food | 1.3 | 1200 | 0.6 | 1.1 |
| 7 | tropical root crop (yam/taro-like) (`tropical_tuber`) | crop | food | 1.5 | 1000 | 0.7 | 1.0 |
| 8 | fruit and oil trees (olive/date/banana-like) (`tree_crop`) | crop | food, oil | 1.5 | 4000 | 0.5 | 0.6 |
| 9 | fibre plant (flax/cotton-like) (`fibre`) | crop | fibre | 1.2 | 2000 | 0.3 | 0.0 |
| 10 | wild cattle (`cattle`) | animal | meat, milk, traction, leather | 1.5 | 1000 | 0 | 1.0 |
| 11 | wild sheep and goats (`sheep_goat`) | animal | meat, milk, wool | 1.0 | 500 | 0 | 0.8 |
| 12 | wild pig (`pig`) | animal | meat | 1.5 | 1000 | 0 | 0.9 |
| 13 | wild horse (`horse`) | animal | riding, traction, war, milk | 2.0 | 2500 | 0 | 0.5 |
| 14 | wild camel (`camel`) | animal | pack, riding, milk, war | 2.0 | 3000 | 0 | 0.4 |
| 15 | wild highland camelid (llama-like) (`llama`) | animal | pack, wool, meat | 1.5 | 3000 | 0 | 0.4 |
| 16 | wild fowl (chicken-like) (`fowl`) | animal | meat, eggs | 0.8 | 1500 | 0 | 0.4 |
| 17 | small grain (millet-like) (`millet`) | crop | food, fodder | 1.2 | 500 | 0.5 | 0.85 |
| 18 | silk moth (silkworm-like) (`silkworm`) | animal | silk | 1.5 | 2000 | 0 | 0.0 |

Cattle and pigs live in temperate rainforest too (southern China, southern Japan), from 1.6.8.
Maize-like grain feeds 1.5x a wheat-like one (1.3 before 1.6.9): far more grain per field and per seed sown.
Millet/sorghum-like grain was slower to tame (difficulty 2.0 from 1.6.15 to 1.11, 1.1 before and after): wild sorghum was harvested ~3,000 years before tamed forms appear, which from 1.12 is its tending years; small millet-like grain likewise 1.6 -> 1.2.
Wheat/barley-like grain is also a winter crop from 1.7.1: where the year is warmer than its range but the coldest month is 4-17 C (fading to 21 C), it suits as by that month, so it grows in Egypt, Mesopotamia, the Indus and the Ganges as it did on Earth (sown in autumn, reaped in spring).
Small millet-like grain is its own species from 1.7.0 (before, millet was the wheat-like grain's homeland in north China): sparse, tiny-seeded wild stands make it slower to tame (difficulty 1.6; from 1.12 tending years 500 and difficulty 1.2) and it yields less (0.85); on Earth its homeland is the middle Yellow River. It is last in the list, so earlier species keep their index.
Tending years (1.12): how long people harvest or hunt a species wild, fully engaged, before they first sow or keep it. Set from Earth's gap between the early Holocene and the first cultivation or herding (less ~500 years for the chance of it happening), times how engaged the foragers who did it were (crowding x how much they lived off it, ~0.3-0.7): none for wheat- and barley-like grain and pulses (harvested since before 10,000 BCE, sown ~9500), 500 for maize-like grain (sown ~7000), millet (~8000) and sheep and goats, 1,000 for tropical roots (manioc and squash in SW Amazonia ~8300, taro at Kuk ~7000), cattle and pigs, 1,200 for rice (Shangshan ~9000, fields ~7000) and highland tubers (~7000), 1,500 for fowl, 2,000 for hardy grain (weeds in fields first), fibre and silk, 2,500 for the horse, 3,000 for camels and llamas, 3,500 for millet/sorghum-like grain (Nabta Playa ~7000, sown ~3500-2500) and 4,000 for fruit and oil trees (grown from cuttings and grafts). `difficulty` is how slowly the tamed form then improves. Wild use (1.12, crops): how much foragers live off the wild form where it grows well, which sets how fast they build up those years: wheat- and barley-like grain 1.0 (the Natufians' staple), tropical roots 0.7 (wild yams, taro and manioc, eaten all year), rice, millet/sorghum-like grain and highland tubers 0.6 (wild potatoes at Monte Verde ~12,500 BCE), millet and fruit and oil trees 0.5, pulses 0.4, hardy grain and fibre 0.3, maize-like grain 0.2 (teosinte's grain is tiny and hard-cased).
Tropical root crops are frost-tender: their suitability fades from full at a coldest month of 15 C to none at 10 C (1.6.16), so they don't grow in the Pampas or the American South.
Sheep and goats are comfortable up to a 29 C year and cattle up to 28 C (1.22; 25 and 26 C before): goats, hair sheep and humped cattle thrive in the hottest herding lands (the Sahel, Sudan, Arabia, the Deccan), which the old limits halved.

## Trade goods (1.8)

`spices`, `incense`, `ivory`, `furs`, `amber`, `stones` (0..1 on land, in patches): where valuable goods
come from. Spices: hot (22-26 C), very wet (1,500-2,500 mm) land, most near the sea. Incense:
hot, dry (20-900 mm) upland near the sea. Ivory: elephant country (tropical savanna and forest,
400+ mm). Furs: boreal forest and cold temperate forest. Amber: cool shores near old forests.
Stones (1.20): prestige stones carried far hand to hand before towns traded (lapis lazuli,
turquoise, carnelian, jade, obsidian): rugged upland (800-2,200 m) and volcanic soil in patches;
on Earth 30 real sources (Badakhshan lapis, Nishapur and Sinai turquoise, Gujarat carnelian,
Khotan and Motagua jade, Anatolian, Aegean, Rift and Mexican obsidian).
On Earth from the real source regions (earth_data.GOODS) plus a damped copy of the climate's.
Salt, gold and silver were already here. Silk comes from the silkworm species (18), kept by
farmers.
Earth's ore deposits (earth_data.ORES, 1.21): the deposits that mattered before 1300 were added:
tin in the Zeravshan, Brittany, the Thai-Burmese belt and Nanling; copper in Sinai, Egypt's Eastern
Desert, Khetri, central Iran (Anarak, Kerman), Tuscany, Wales, Ireland, the Slovak ore mountains,
Kazakhstan, Shanxi, west Mexico and Falun; gold on the Zimbabwe plateau, at Kolar, in Colchis,
Colombia, Sumatra and northern Japan; silver in Panjshir, Shash-Ilaq, the Harz, Sardinia and Taxco.

## Climate over time

`worldgen.ClimateHistory(world).at(year)` gives the temperature change and rainfall factor per
cell, rain added by the early-Holocene monsoon (`extra_rain_mm`, from 1.6.14: up to 400 mm a
year around 19 degrees north until ~3000 BCE, the "green Sahara"), the flood factor (1.6.17: rivers
fail with abrupt droughts), sea level, droughts and
volcanic cooling for any simulation year (year 0 = about 10,000 BCE). See
`worldgen/climate_history.py`. Two dated northern-hemisphere events (1.6.17), on every world: the
8.2 ka event (~6250-6100 BCE: up to 1.5 C colder toward the pole, rain x0.8 at 20-45 N) and the
4.2 ka megadrought (~2200-1900 BCE: rain and river floods x0.7 at 20-45 N).

## Versions

`data_version` changes whenever a field is added, removed or changes meaning, so a
program can check it before trusting saved data.

"""Earth (seed 0): where each wild species starts, where soils differ, and where the ores are.

HOMELANDS  species key -> [(lat, lon, radius_km), ...]: the wild ancestor's core range or
           domestication centre. Ranges then spread from these through suitable habitat
           as on any world (nature.species_native), up to REACH_KM.
SOILS      [(lat, lon, radius_km, fertility 0..1), ...]: soil regions the biome alone
           misjudges (old shields, leached tropical uplands, black earths, loess, volcanic).
ORES       mineral -> [(lat, lon, radius_km, richness 0..1), ...]: known ore regions,
           mostly those worked in antiquity or famous since. Elsewhere a damped copy of
           the generator's geology applies (iron stays mostly geological).

Positions are approximate (the map's cells are ~25-100 km); they stand for regions, not
mines, and follow the general consensus of archaeology and economic geology rather than
one source. For further reading: Zohary, Hopf & Weiss, "Domestication of Plants in the
Old World"; Larson et al. (2014, PNAS) on animal domestication; the USGS's mineral
resource publications for ore regions. Corrections welcome.
"""

# -------------------------------------------------------------- wild species
HOMELANDS = {
    # wild einkorn, emmer and barley: the Fertile Crescent
    "temperate_grain": [(37.0, 40.0, 450), (34.0, 46.5, 350), (32.5, 36.0, 250)],
    # foxtail and broomcorn millet: the middle Yellow River and the hills north of it
    # (cultivated there ~8000 BCE, a staple by ~6500)
    "millet": [(35.0, 111.0, 400), (38.0, 114.0, 300)],
    # wild rye and oats: eastern Anatolia, Transcaucasia and northwest Iran (they reached
    # Europe and the steppe later, as weeds in wheat fields, and were tamed there as such)
    "cold_grain": [(39.5, 42.0, 450), (41.0, 45.5, 300)],
    # wild rice: the middle and lower Yangtze; the Ganges plain
    "wet_grain": [(30.0, 116.0, 400), (30.5, 112.0, 300), (25.5, 85.0, 400)],
    # sorghum and pearl millet: the Sahel and Sudan; browntop and little millet: the Deccan
    "tropical_grain": [(13.0, 30.0, 500), (14.0, -2.0, 600), (16.0, 77.0, 400)],
    # teosinte, maize's ancestor: the Balsas valley
    "slow_grain": [(18.3, -100.5, 250)],
    # lentils, peas, chickpeas (Fertile Crescent); soybean (north China); beans (Mesoamerica, Andes)
    "legume": [(37.0, 40.0, 450), (36.0, 116.0, 400), (19.0, -99.0, 350), (-12.0, -76.0, 300)],
    # wild potato: around Lake Titicaca and the central Andes
    "highland_tuber": [(-15.8, -69.5, 350), (-12.0, -75.0, 300)],
    # yams (West Africa), taro and yams (New Guinea), cassava (southern Amazonia); mainland
    # Southeast Asia farmed rice first (taro there came later, as a minor crop)
    "tropical_tuber": [(7.5, 2.0, 500), (-5.5, 143.0, 450), (-11.0, -60.0, 500)],
    # olive and grape (Levant, Aegean), date palm (Gulf), banana (New Guinea), cacao (upper Amazon)
    "tree_crop": [(33.0, 35.5, 300), (38.0, 24.0, 300), (30.0, 47.5, 300), (-5.5, 143.0, 400),
                  (-3.0, -74.0, 350)],
    # cotton (Indus, Mesoamerica, coastal Peru), flax (Fertile Crescent), hemp (north China)
    "fibre": [(27.0, 68.5, 350), (18.0, -96.0, 350), (-8.0, -79.0, 250), (37.0, 40.0, 350), (35.0, 110.0, 400)],
    # aurochs: across the Near East and Europe; zebu: the Indus; and North Africa
    "cattle": [(37.0, 40.0, 500), (48.0, 15.0, 600), (27.0, 68.5, 400), (32.0, 5.0, 400)],
    # mouflon and bezoar goat: the Zagros and eastern Anatolia
    "sheep_goat": [(35.5, 46.0, 400), (38.5, 41.0, 350)],
    # wild boar: Anatolia, central China, Europe
    "pig": [(38.0, 40.0, 400), (33.0, 110.0, 500), (48.0, 15.0, 500)],
    # wild horse: the Pontic-Caspian steppe and Kazakhstan
    "horse": [(48.5, 44.0, 500), (51.0, 66.0, 600)],
    # dromedary (southern Arabia) and Bactrian camel (Mongolia, Gobi)
    "camel": [(18.0, 48.0, 500), (44.0, 100.0, 500)],
    # guanaco and vicuna: the Andean altiplano
    "llama": [(-17.0, -68.5, 400), (-10.0, -76.0, 300)],
    # red junglefowl: Southeast Asia and south China
    "fowl": [(19.0, 100.0, 500), (22.0, 108.0, 400)],
}

# How far each species' wild range may spread from its homelands on Earth (km): where the
# real range is smaller than the habitat model would allow. (Wild emmer, einkorn and barley
# grow within ~500-700 km of the Fertile Crescent: the Levant, SE Anatolia, the Zagros.
# Rice was tamed on the Yangtze and reached mainland Southeast Asia only ~2500-2000 BCE.
# Maize's ancestor (Balsas teosinte) grows only in southwestern Mexico; wild lentils,
# peas, soybeans and beans stay near their homelands: Texas and eastern North America
# had none to tame. Wild manioc grows on the southern rim of the Amazon, not across the
# continent; wild yams in West Africa's yam belt. Wild rye and oats stay in the uplands of
# eastern Anatolia, the Caucasus and Iran; wild mouflon and bezoar goats from Anatolia to the
# Zagros and the Iranian plateau, not on the open steppe or in Europe. Wild cattle and boar
# did range from Spain to China and stay wide: who tamed them is decided by who farmed.)
# The silk moth: north and central China (1.8).
HOMELANDS["silkworm"] = [(34.0, 113.0, 500)]

REACH_KM = {
    "temperate_grain": 350, "cold_grain": 200, "wet_grain": 600, "slow_grain": 250, "highland_tuber": 900,
    "legume": 400, "tropical_tuber": 700, "millet": 500, "silkworm": 600,
    "sheep_goat": 450, "horse": 2500, "camel": 1800, "llama": 1400, "fowl": 1500,
}

# -------------------------------------------------------------------- soils
# Earth's soils where they differ most from what the biome alone suggests: [(lat, lon,
# radius_km, fertility 0..1)], blended in toward the centre (before river silt, which keeps
# valleys and deltas rich). After the FAO-UNESCO Soil Map of the World and the USDA soil
# orders: weathered oxisols and ultisols on old shields and tropical uplands are poor;
# vertisols, mollisols, loess and young volcanic soils are rich.
SOILS = [
    # poor: leached tropical uplands and old shields
    (17.5, 102.5, 550, 0.30),   # Indochina uplands and the Khorat plateau (sandy, leached)
    (20.5, 97.0, 350, 0.35),    # Shan and Burmese hills
    (1.0, 114.0, 650, 0.25),    # Borneo
    (-13.0, -50.0, 1000, 0.30), # Brazilian shield and the Cerrado (oxisols)
    (4.0, -60.0, 600, 0.25),    # Guiana shield
    (-4.0, -63.0, 1300, 0.25),  # Amazon terra firme
    (-10.0, 27.0, 1100, 0.35),  # miombo woodland belt
    (0.0, 22.0, 900, 0.25),     # Congo basin
    (8.0, -2.0, 700, 0.40),     # Guinea coast uplands
    (55.0, -80.0, 1300, 0.20),  # Canadian shield
    (63.0, 18.0, 650, 0.25),    # Fennoscandian shield
    (32.5, -83.5, 600, 0.45),   # southeastern US coastal plain (ultisols)
    (-8.0, -40.0, 650, 0.35),   # Brazil's caatinga (thin, stony soils on the crystalline shield)
    (-23.5, -61.0, 550, 0.40),  # the Gran Chaco (droughty, salty plains)
    # rich: black earths, loess, young volcanic soils
    (19.0, 76.0, 550, 0.80),    # Deccan black cotton soils (vertisols on the traps)
    (36.0, 112.0, 650, 0.85),   # loess plateau and North China plain
    (26.5, 82.0, 650, 0.80),    # Indo-Gangetic alluvium
    (23.8, 88.6, 330, 0.80),    # the lower Ganges and the Bengal delta (alluvium, not leached uplands: 1.10.1)
    # south India and Sri Lanka (1.10.2): red soils (alfisols) of middling fertility, not leached oxisols;
    # the river deltas that fed the Cholas and the Andhra kingdoms are rich alluvium
    (11.0, 78.3, 330, 0.60),    # Tamil Nadu's red soils
    (14.0, 76.8, 380, 0.58),    # the Karnataka and Rayalaseema plateau
    (8.3, 80.6, 160, 0.55),     # Sri Lanka's dry zone (reddish-brown earths)
    (10.8, 79.3, 120, 0.80),    # the Kaveri delta
    (16.5, 81.3, 160, 0.80),    # the Krishna and Godavari deltas
    # (1.16.0) the coasts the hot, wet climate leached too far: Kalinga's delta, Kerala's
    # paddy plains and laterite midlands, and Sri Lanka's wet zone (red-yellow podzolic soils)
    (20.4, 86.0, 120, 0.78),    # the Mahanadi, Brahmani and Baitarani deltas (coastal Odisha)
    (10.0, 76.4, 170, 0.55),    # Kerala's coast and midlands
    (6.9, 80.3, 90, 0.50),      # Sri Lanka's wet zone
    # the Fertile Crescent's dry-farming belt (1.13.0): deep red and basalt soils under scrub, where
    # water, not soil, was the limit (the Hauran fed Rome; the Jazira and north Syria, Assyria)
    (32.8, 36.3, 110, 0.80),    # the Hauran (basalt soils)
    (33.5, 36.35, 50, 0.80),    # the Ghouta of Damascus (the Barada's silt)
    (36.0, 37.2, 150, 0.75),    # the north Syrian plain (Aleppo, Idlib)
    (36.8, 39.8, 260, 0.75),    # the Jazira (Harran, the Balikh and the Khabur)
    (37.8, 32.8, 140, 0.70),    # the Konya plain (old lake beds)
    # Iran's river oases (1.13.1): silt of rivers that end in the plateau's basins
    (32.65, 51.67, 60, 0.75),   # Isfahan (the Zayandeh Rud)
    (29.95, 52.85, 50, 0.75),   # the Marvdasht plain and Shiraz (the Kor)
    (31.0, 61.6, 70, 0.75),     # Sistan (the Helmand's delta)
    (9.0, 39.0, 450, 0.75),     # Ethiopian highlands (volcanic)
    (19.3, -99.0, 400, 0.85),   # Trans-Mexican volcanic belt
    (14.5, -90.5, 300, 0.80),   # Guatemalan and Salvadoran volcanic highlands
    (-7.3, 110.0, 400, 0.85),   # Java (volcanic)
    (-6.9, 107.5, 250, 0.85),   # west Java (volcanic)
    (-7.8, 112.8, 250, 0.85),   # east Java (volcanic)
    (-8.4, 115.5, 180, 0.85),   # Bali and Lombok (volcanic)
    (-13.0, -73.5, 650, 0.65),  # central Andean valleys (Cuzco, Mantaro, Ayacucho)
    (-16.0, -69.0, 450, 0.60),  # the Titicaca basin
    (32.8, 130.8, 300, 0.75),   # Kyushu (volcanic ash and alluvium)
    (34.8, 135.0, 400, 0.75),   # Inland Sea, Kinai and the Nobi plain (alluvium)
    (37.0, 139.5, 400, 0.75),   # Kanto and southern Tohoku (volcanic ash)
    # (1.17.0) Soils the biome alone gets wrong, from a check of 80 farming regions against
    # the FAO soil map. Too rich: dry or sandy lands the climate makes grassland.
    (53.3, 10.5, 260, 0.55),    # the north German plain (sandy glacial outwash, the Geest and Heide)
    (52.6, 20.0, 380, 0.60),    # the Polish plain (sandy and loamy glacial soils)
    # ... but the loess belt along their southern edge is among Europe's best farmland
    (52.0, 11.4, 140, 0.85),    # the Magdeburg Borde and the Saxon loess
    (50.9, 17.0, 160, 0.80),    # Silesia's loess
    (50.3, 20.5, 130, 0.78),    # Lesser Poland's loess (Krakow, Sandomierz)
    (52.7, 18.5, 90, 0.80),     # Kujawy's black earth
    (40.5, -4.0, 330, 0.55),    # the Iberian meseta (thin calcareous and stony soils)
    (-31.5, 117.5, 500, 0.30),  # southwest Australia (deeply leached sands and laterite)
    (-34.0, 145.0, 450, 0.55),  # the Murray-Darling plains (red-brown earths)
    (-19.0, 47.0, 330, 0.40),   # Madagascar's highlands (ferralsols)
    # Too poor: river plains and volcanic uplands the climate leached or dried
    (30.8, 74.5, 330, 0.70),    # the Punjab's doabs (alluvium between the five rivers)
    (20.8, 106.2, 110, 0.80),   # the Red River delta
    (22.8, 113.3, 100, 0.78),   # the Pearl River delta
    (15.5, 120.7, 140, 0.70),   # central Luzon (alluvium and volcanic ash)
    (0.4, 32.5, 280, 0.65),     # the Lake Victoria basin (Buganda's red nitisols)
    (-0.6, 37.0, 220, 0.75),    # the Kenya highlands (volcanic soils of Mount Kenya and the Aberdares)
    (38.0, -121.0, 330, 0.75),  # California's Central Valley (alluvium)
]

# Earth's young volcanic soils: [(lat, lon, radius_km, strength 0..1)], the strongest disc
# wins. Fresh ash renews these soils as river silt does a floodplain, so they were farmed
# year after year and carried some of the densest farming anywhere (Java and Bali's sawah,
# the Basin of Mexico, the Rwandan highlands, Campania, the Kanto plain).
# How rich the sea is, beyond how much shallow shelf there is (1.10). Upwelling and cold
# currents carry nutrients to the surface, so some deep-water coasts with narrow shelves
# were the richest fishing on Earth (Japan where the Kuroshio meets the Oyashio, the
# salmon and upwelling coast of the Pacific Northwest, California, Peru), while the
# Mediterranean and the Red Sea, with plenty of shelf, are poor, clear seas.
# RICH_SEAS: [(lat, lon, radius_km, richness 0..1)], added to the shelf's fish.
RICH_SEAS = [
    (39.0, 142.3, 400, 0.9),    # Sanriku and Tohoku's Pacific coast (the Oyashio meets the Kuroshio)
    (43.5, 144.0, 450, 0.9),    # Hokkaido and the southern Sea of Okhotsk
    (35.3, 140.4, 250, 0.7),    # Kanto and the Boso peninsula
    (38.5, 139.0, 300, 0.5),    # Japan's Sea of Japan coast
    (33.0, 131.0, 300, 0.5),    # Kyushu and the Inland Sea
    (37.0, 129.6, 200, 0.4),    # Korea's east coast
    (55.0, 157.0, 700, 0.9),    # Kamchatka and the Sea of Okhotsk
    (57.0, -160.0, 900, 0.9),   # the Bering Sea, the Aleutians and the Alaska peninsula
    (55.0, -133.0, 700, 1.0),   # southeast Alaska and British Columbia (salmon, herring, eulachon)
    (47.0, -124.3, 350, 0.9),   # Washington and Oregon
    (37.0, -122.5, 500, 0.8),   # California's upwelling coast
    (29.0, -115.5, 400, 0.7),   # Baja California
    (-12.0, -77.5, 800, 1.0),   # Peru (the Humboldt current: anchovy)
    (-24.0, -70.7, 600, 0.9),   # northern Chile
    (-36.5, -73.2, 400, 0.7),   # central Chile
    (-25.0, 14.3, 800, 0.9),    # Namibia (the Benguela current)
    (-32.5, 17.8, 300, 0.7),    # the western Cape
    (23.5, -16.5, 700, 0.9),    # Mauritania and Western Sahara (the Canary current)
    (31.0, -10.0, 350, 0.6),    # Atlantic Morocco
    (17.5, 56.0, 500, 0.7),     # Oman and the Arabian Sea's summer upwelling
    (10.5, 51.5, 400, 0.6),     # Somalia
    (11.0, 75.3, 400, 0.6),     # India's Malabar coast
    (66.0, 12.5, 700, 0.8),     # Norway (cod, herring)
    (64.0, -19.0, 400, 0.8),    # Iceland
    (46.5, -53.0, 600, 0.9),    # Newfoundland and the Grand Banks
    (43.5, -68.5, 300, 0.7),    # the Gulf of Maine
    (-45.0, -65.0, 700, 0.6),   # Patagonia
]
# POOR_SEAS: [(lat, lon, radius_km, factor)]: the shelf's fish scaled by this (clear,
# nutrient-poor seas).
POOR_SEAS = [
    (35.0, 24.0, 1100, 0.5),    # the eastern Mediterranean
    (39.0, 6.0, 800, 0.6),      # the western Mediterranean
    (41.5, 16.5, 450, 0.7),     # the Adriatic and Ionian
    (20.0, 38.5, 900, 0.5),     # the Red Sea
]

VOLCANIC_SOILS = [
    (-7.3, 110.0, 350, 1.0),    # central Java
    (-6.9, 107.5, 220, 1.0),    # west Java
    (-7.8, 112.8, 220, 1.0),    # east Java
    (-8.4, 115.8, 180, 1.0),    # Bali and Lombok
    (-0.5, 100.5, 300, 0.6),    # Sumatra's Padang highlands
    (2.5, 98.8, 200, 0.7),      # Lake Toba and the Batak highlands
    (15.5, 120.8, 250, 0.7),    # central Luzon
    (10.3, 123.0, 250, 0.6),    # Negros and the Visayas
    (1.2, 124.8, 120, 0.7),     # Minahasa (north Sulawesi)
    (19.3, -99.0, 380, 1.0),    # the Trans-Mexican volcanic belt (Basin of Mexico, Puebla, Michoacan)
    (14.3, -90.0, 280, 1.0),    # Guatemalan and Salvadoran highlands
    (11.5, -85.8, 250, 0.8),    # Nicaragua and Costa Rica's central valley
    (-1.0, -78.5, 250, 0.8),    # Ecuador's highland basins
    (4.5, -75.5, 250, 0.6),     # Colombia's central cordillera
    (9.0, 39.0, 450, 0.6),      # the Ethiopian highlands
    (-2.0, 29.5, 250, 0.8),     # Kivu, Rwanda and Burundi
    (5.5, 10.3, 200, 0.6),      # Mount Cameroon and the Bamenda highlands
    (-1.0, 37.0, 250, 0.5),     # Mount Kenya and Kilimanjaro's slopes
    (32.8, 130.8, 200, 0.8),    # Kyushu
    (36.0, 139.5, 200, 0.8),    # the Kanto plain
    (40.8, 14.4, 100, 0.9),     # Campania (Vesuvius)
    (37.7, 15.0, 70, 0.8),      # Etna
    (19.8, -155.5, 200, 1.0),   # Hawaii
    (-38.5, 176.0, 250, 0.6),   # New Zealand's North Island
]

# Earth's narrow valleys: big rivers through rock, whose farmable floodplain is a strip a
# few km wide, not the broad basins the coarse map suggests: [(lat, lon, radius_km, most
# floodplain 0..1)], full over most of the radius (1.22). The Nile through Nubia runs past
# cataracts between rock walls (strips of 1-3 km; none in the Batn el-Hajar), the Blue Nile's
# banks stand high above its flood (no basin farming before the Sennar dam, 1925), and the
# Senegal's flood-retreat land (the walo) is a band ~10-20 km wide.
VALLEYS = [
    (23.5, 32.4, 90, 0.06),     # above Aswan: the First Cataract and Kalabsha
    (22.0, 31.6, 220, 0.06),    # Lower Nubia (to the Second Cataract)
    (21.0, 30.9, 180, 0.05),    # Batn el-Hajar and the Third Cataract
    (19.4, 30.2, 130, 0.15),    # the Dongola Reach: some broad basins (Kerma)
    (18.0, 31.2, 200, 0.06),    # the cataract country of the great bend (the map's river cuts
                                #   across the Bayuda instead of looping by Abu Hamed)
    (16.2, 32.3, 170, 0.10),    # Shendi to Khartoum
    (14.0, 33.5, 250, 0.08),    # the Blue Nile below Sennar and the Gezira
    (12.0, 34.5, 200, 0.08),    # the Blue Nile above Sennar
    (16.0, -14.0, 300, 0.15),   # the Senegal's middle valley
]

# Earth's great swamps and flooded grasslands, where the flood stands too long for a crop on
# its retreat: grazed on their margins, not farmed (1.22): [(lat, lon, radius_km, wetland
# 0..1, most floodplain 0..1)]. Wetland is raised and floodplain lowered, fully over most of the radius.
SWAMPS = [
    (8.0, 30.8, 320, 0.85, 0.05),   # the Sudd and the Bahr el Ghazal
    (8.5, 33.3, 120, 0.7, 0.05),    # the Machar marshes
    (-18.0, -57.0, 350, 0.85, 0.05),  # the Pantanal
    (-28.5, -57.2, 150, 0.7, 0.05),   # the Esteros del Ibera
    (-33.8, -58.8, 120, 0.7, 0.1),    # the Parana delta
    (7.5, -68.5, 300, 0.6, 0.05),     # the flooded llanos of the Apure
    (11.5, 15.0, 200, 0.5, 0.15),     # Lake Chad's floodplains (the yaeres of the Logone and Chari)
]

# Earth's humid grasslands, kept open by fire and grazing where the rain would grow forest
# (the climate alone makes them temperate forest): [(lat, lon, radius_km), ...]. Within
# the radius, forest and savanna become grassland.
GRASSLANDS = [
    (41.0, -94.0, 650),         # tallgrass prairie: Iowa, Illinois, Missouri, Kansas, Nebraska
    (35.0, -98.0, 500),         # southern plains: Oklahoma, north Texas, the Cross Timbers
    (30.5, -98.5, 300),         # Blackland prairie and the Edwards Plateau
    (-34.5, -61.0, 500),        # the Pampas
    (-32.5, -56.5, 300),        # Uruguay's campos
]

# -------------------------------------------------------------------- ores
ORES = {
    "tin": [(50.3, -5.2, 120, 1.0),     # Cornwall
            (50.5, 13.0, 120, 0.9),     # Erzgebirge
            (42.5, -7.5, 200, 0.8),     # Galicia and northern Portugal
            (3.5, 101.5, 350, 1.0),     # Malay peninsula
            (25.0, 103.5, 250, 0.9),    # Yunnan (Gejiu)
            (-19.0, -66.0, 300, 0.9),   # Bolivian tin belt
            (9.5, 8.8, 150, 0.8),       # Jos plateau
            (34.0, 66.0, 250, 0.6),     # Afghanistan
            (-1.5, 106.0, 250, 0.8),    # Bangka and Belitung
            # (1.21) the rest of the tin that mattered before 1300:
            (39.3, 67.8, 150, 0.8),     # Zeravshan (Mushiston, Karnab): Central Asia's Bronze Age mines
            (47.9, -3.0, 150, 0.7),     # Brittany
            (12.5, 98.8, 350, 0.8),     # the Thai-Burmese tin belt (Tenasserim)
            (25.0, 112.0, 250, 0.7)],   # Nanling (Hunan and Guangxi)
    "copper": [(35.0, 33.0, 120, 1.0),  # Cyprus
               (37.7, -6.6, 150, 0.9),  # Rio Tinto, Iberian pyrite belt
               (38.5, 39.5, 250, 0.8),  # eastern Anatolia (Ergani)
               (44.0, 22.0, 250, 0.8),  # Balkans (Rudna Glava, Bor)
               (30.6, 35.4, 120, 0.7),  # Wadi Arabah (Timna, Faynan)
               (29.0, 33.4, 120, 0.7),  # Sinai (Wadi Maghara, Serabit el-Khadim) (1.21)
               (26.5, 33.8, 220, 0.6),  # Egypt's Eastern Desert (Wadi Dara and the Red Sea hills) (1.21)
               (24.0, 57.0, 200, 0.7),  # Oman (Magan)
               (-23.0, -69.0, 500, 1.0),  # Atacama
               (-12.0, 27.5, 400, 1.0),   # Central African copperbelt
               (47.0, -88.5, 250, 0.9),   # Lake Superior native copper
               (53.0, 59.0, 300, 0.7),    # Urals
               (47.5, 91.0, 300, 0.6),    # Altai
               (31.0, 117.5, 250, 0.7),   # lower Yangtze (Tonglushan)
               # (1.21) the rest of the copper that mattered before 1300:
               (28.0, 75.8, 150, 0.7),    # Khetri, Rajasthan: the Harappans' copper
               (33.3, 53.7, 150, 0.7),    # Anarak and Talmessi, central Iran
               (29.9, 55.5, 200, 0.7),    # Kerman (Shahr-i Babak)
               (43.1, 10.9, 100, 0.6),    # Tuscany (Colline Metallifere)
               (53.2, -3.9, 80, 0.5),     # Great Orme, Wales
               (52.0, -9.6, 80, 0.5),     # Ross Island, Ireland
               (48.7, 19.3, 120, 0.6),    # the Slovak ore mountains
               (47.8, 67.7, 200, 0.7),    # Zhezkazgan, Kazakhstan
               (35.2, 111.5, 150, 0.7),   # Zhongtiao Shan, Shanxi: the Shang's copper
               (19.0, -101.5, 200, 0.6),  # Michoacan, west Mexico
               (60.6, 15.6, 100, 0.7)],   # Falun
    "iron": [(31.5, 106.0, 400, 0.6),   # Sichuan
             (47.0, 1.5, 400, 0.6),     # France
             (48.0, 33.5, 250, 0.8),    # Kryvyi Rih
             (-22.0, -44.0, 300, 0.9),  # Minas Gerais
             (-22.5, 118.0, 400, 0.9),  # Pilbara
             (47.5, -92.5, 250, 0.8),   # Mesabi range
             (21.5, 85.0, 300, 0.7),    # Odisha and Jharkhand
             (67.8, 20.2, 200, 0.8),    # Kiruna
             (10.0, 12.0, 500, 0.5)],   # West African bloomery iron
    "gold": [(21.0, 33.0, 500, 1.0),    # Nubia
             (39.5, 27.5, 200, 0.7),    # Lydia (Pactolus)
             (45.5, 23.0, 150, 0.8),    # Transylvania
             (42.5, -6.8, 150, 0.7),    # Las Medulas
             (-26.2, 28.0, 250, 1.0),   # Witwatersrand
             (12.0, -10.0, 400, 0.8),   # Bambuk and Bure (West Africa)
             (6.0, -1.5, 250, 0.8),     # Gold Coast
             (-7.0, -76.0, 400, 0.7),   # Andes
             (39.0, -120.5, 300, 0.8),  # California
             (62.0, 130.0, 600, 0.7),   # Siberia
             (-31.0, 121.5, 300, 0.8),  # Western Australia
             # (1.21) gold that drew trade before 1300 (the Witwatersrand reef lay too deep until 1886):
             (-19.5, 30.5, 350, 0.9),   # the Zimbabwe plateau (Great Zimbabwe, Kilwa's trade)
             (12.95, 78.3, 120, 0.8),   # Kolar
             (42.3, 42.5, 150, 0.6),    # Colchis
             (5.5, -75.0, 300, 0.8),    # Colombia (the Muisca, Quimbaya)
             (-0.5, 100.5, 250, 0.7),   # Sumatra (Minangkabau)
             (39.0, 141.0, 150, 0.7)],  # Mutsu, northern Japan
    "silver": [(37.7, 24.05, 80, 1.0),  # Laurion
               (37.6, -1.0, 150, 0.8),  # Iberia (Cartagena)
               (37.7, -6.6, 120, 0.8),  # Rio Tinto (Tartessos, the Phoenicians' Huelva)
               (37.4, 34.6, 100, 0.8),  # Taurus (Bolkardag)
               (-19.6, -65.75, 150, 1.0),  # Potosi
               (22.8, -102.6, 250, 1.0),   # Zacatecas
               (21.0, -101.3, 200, 0.8),   # Guanajuato
               (50.6, 13.0, 120, 0.8),     # Erzgebirge
               (35.1, 132.4, 100, 0.8),    # Iwami
               (40.5, 30.0, 250, 0.6),     # Anatolia
               # (1.21) medieval silver:
               (35.3, 69.7, 120, 0.7),     # Panjshir
               (41.0, 70.0, 150, 0.7),     # Shash and Ilaq (the Samanids' dirhams)
               (51.9, 10.4, 80, 0.8),      # the Harz (Rammelsberg, ~968)
               (39.3, 8.5, 80, 0.6),       # Sardinia (Iglesias)
               (18.5, -99.6, 120, 0.8)],   # Taxco
    "coal": [(51.5, -1.5, 300, 0.9), (51.5, 7.0, 150, 1.0), (50.5, 19.0, 150, 0.8), (48.0, 38.0, 200, 0.9),
             (38.0, -81.0, 400, 1.0), (54.0, 87.0, 300, 0.9), (38.0, 112.0, 400, 1.0), (23.5, 86.5, 200, 0.8),
             (-32.5, 151.0, 300, 0.8), (-26.0, 29.0, 300, 0.8)],
    "oil": [(27.0, 50.0, 500, 1.0),     # the Gulf
            (40.4, 50.0, 150, 0.8),     # Baku
            (31.5, -102.0, 300, 0.9),   # Permian basin
            (29.0, -92.0, 400, 0.8),    # Gulf of Mexico coast
            (8.0, -67.0, 400, 0.9),     # Venezuela
            (5.0, 6.0, 300, 0.8),       # Niger delta
            (61.0, 73.0, 500, 0.9),     # western Siberia
            (57.0, 3.0, 300, 0.7),      # North Sea
            (28.0, 18.0, 400, 0.7),     # Libya
            (56.0, -112.0, 300, 0.7)],  # Alberta
    "saltpeter": [(-22.0, -69.5, 300, 1.0),  # Atacama nitrate fields
                  (25.0, 86.0, 300, 0.7),    # Bihar
                  (34.0, 109.0, 300, 0.5)],  # north China
}


# ------------------------------------------------------------------ lakes
# Earth's elevation records lake beds, not lake surfaces, so the model can't tell lakes
# from low ground. Each lake: points along its length (one for a round lake), its surface
# (m), its area (km2; the Aral and Chad as they were before 20th-century irrigation and
# drought), and whether it has no outlet (its rivers end there). Big enough to show on the map; the Caspian is kept as
# an inland sea (it lies below sea level).
LAKES = [
    ("Superior", [(47.0, -91.5), (47.7, -88.5), (47.3, -85.0)], 183, 82100, False),
    ("Michigan", [(45.8, -86.8), (43.5, -87.2), (41.8, -87.0)], 176, 58000, False),
    ("Huron", [(45.9, -83.6), (44.5, -82.2), (43.3, -82.0)], 176, 59600, False),
    ("Erie", [(42.0, -83.2), (42.3, -81.0), (42.7, -79.2)], 174, 25700, False),
    ("Ontario", [(43.3, -79.6), (43.6, -77.5), (43.9, -76.4)], 75, 18960, False),
    ("Winnipeg", [(50.6, -96.9), (52.5, -97.8), (53.7, -98.5)], 217, 24500, False),
    ("Great Bear", [(66.0, -123.5), (66.0, -120.0)], 156, 31000, False),
    ("Great Slave", [(61.3, -116.5), (61.7, -113.5), (62.5, -110.8)], 156, 27200, False),
    ("Athabasca", [(58.6, -111.0), (59.3, -108.0)], 213, 7850, False),
    ("Nicaragua", [(12.2, -86.0), (11.1, -85.0)], 32, 8264, False),
    ("Titicaca", [(-15.4, -69.7), (-16.3, -69.0)], 3812, 8372, False),
    ("Great Salt Lake", [(41.5, -112.6), (40.8, -112.3)], 1280, 4400, True),
    ("Ladoga", [(61.6, 31.0), (60.6, 31.5)], 5, 17700, False),
    ("Onega", [(62.6, 35.0), (61.2, 35.5)], 33, 9700, False),
    ("Vanern", [(59.2, 12.7), (58.8, 14.0)], 44, 5650, False),
    ("Baikal", [(55.7, 109.5), (53.5, 108.0), (51.6, 104.5)], 456, 31500, False),
    ("Balkhash", [(46.3, 73.6), (46.6, 76.0), (46.6, 79.0)], 342, 16400, True),
    ("Aral", [(46.5, 61.0), (44.5, 59.5), (43.7, 58.8)], 53, 68000, True),
    ("Issyk-Kul", [(42.5, 76.3), (42.3, 78.0)], 1607, 6236, True),
    ("Van", [(38.6, 42.9)], 1640, 3755, True),
    ("Urmia", [(38.2, 45.4), (37.2, 45.6)], 1270, 5200, True),
    ("Victoria", [(-1.0, 33.0)], 1134, 68800, False),
    ("Tanganyika", [(-3.4, 29.3), (-6.0, 29.7), (-8.7, 31.0)], 773, 32600, False),
    ("Malawi", [(-9.6, 34.0), (-12.0, 34.5), (-14.3, 35.2)], 474, 29600, False),
    ("Turkana", [(4.5, 36.0), (2.6, 36.6)], 360, 6405, True),
    ("Chad", [(13.0, 14.5)], 282, 20000, True),
]

# Oases and valleys watered by rivers and springs too small for the grid (well under the
# 75 m3/s it maps), where canals watered the fields (1.13.0). Each: (lat, lon, radius_km,
# irrigable 0..1), raising `irrigable` toward it.
OASES = [
    (33.5, 36.35, 40, 0.8),     # Damascus and the Ghouta (the Barada)
    (34.9, 36.7, 60, 0.6),      # the Orontes at Homs and Hama (norias, canals)
    (35.7, 36.35, 40, 0.6),     # the Ghab (the Orontes' marshy valley)
    (32.3, 35.55, 50, 0.6),     # the Jordan valley
    (36.2, 37.15, 30, 0.4),     # Aleppo (the Quweiq)
    (32.65, 51.67, 60, 0.7),    # Isfahan (the Zayandeh Rud, 1.13.1)
    (29.95, 52.85, 50, 0.6),    # the Marvdasht plain and Shiraz (the Kor, 1.13.1)
    (31.0, 61.6, 70, 0.7),      # Sistan (the Helmand's delta, 1.13.1)
]

# Gorges too narrow for the stored grid (a few km wide in ~25 km cells): without them the
# basins behind them fill into great false lakes. Each: points along the river (lat, lon,
# river level m), cut into the ground on every map size.
GORGES = {
    "Danube, Iron Gates": [(44.82, 20.45, 70), (44.75, 21.3, 66), (44.65, 22.0, 58), (44.62, 22.6, 45),
                           (44.3, 23.0, 38), (43.9, 23.6, 28), (43.7, 24.5, 22)],
    "Yangtze, Three Gorges": [(29.56, 106.55, 160), (29.7, 107.4, 140), (30.8, 108.4, 110), (31.0, 109.5, 90),
                              (31.07, 109.9, 80), (31.04, 110.3, 70), (30.7, 111.3, 45), (30.33, 112.2, 30)],
    # From Mbandaka through the narrow channel across the Bateke plateau to Malebo Pool,
    # then down the falls (without the channel the river spills west through Gabon).
    "Congo, Livingstone Falls": [(0.05, 18.26, 300), (-1.0, 17.15, 296), (-2.16, 16.23, 292), (-3.18, 16.2, 286),
                                 (-3.85, 15.95, 280), (-4.3, 15.3, 270),(-4.9, 14.4, 200), (-5.5, 13.8, 100), (-5.8, 13.45, 20),
                                 (-5.85, 13.05, 5), (-6.0, 12.4, 0)],
    # The Niger's bend past Tombouctou and through the Tossaye gorge (without it the river
    # spills west into the Senegal).
    "Niger, Tombouctou bend": [(13.44, -6.26, 285), (14.5, -4.2, 268), (15.9, -3.5, 263), (16.77, -3.0, 260),
                               (16.95, -0.6, 255), (16.27, -0.04, 250), (15.4, 0.9, 240), (13.5, 2.1, 180)],
    # The Amur through the Lesser Khingan and down its lower course to the Sea of Okhotsk
    # (without it the river spills south down the Ussuri to the Sea of Japan).
    "Amur, lower course": [(50.27, 127.53, 125), (49.2, 129.7, 95), (48.8, 130.6, 80), (47.9, 132.6, 50),
                           (48.48, 135.07, 35), (49.6, 136.6, 25), (50.55, 137.0, 20), (51.4, 138.0, 12),
                           (52.4, 139.7, 6), (53.14, 140.7, 2), (52.95, 141.2, 0)],
    # The Euphrates (Karasu and Murat) through its Taurus canyons and down through Syria,
    # and the Tigris past Mosul (without them the Euphrates is a trickle in Syria and the
    # Tigris turns south down the Khabur).
    "Euphrates, Karasu": [(39.7, 39.5, 1150), (39.26, 38.49, 850), (38.80, 38.75, 690)],
    "Euphrates, Murat": [(38.74, 41.5, 1250), (38.69, 39.93, 850), (38.80, 38.75, 690)],
    "Euphrates, Taurus to Syria": [(38.80, 38.75, 690), (38.23, 39.12, 560), (37.48, 38.32, 380),
                                   (37.03, 37.98, 340), (36.83, 38.01, 325), (35.95, 39.0, 245),
                                   (35.33, 40.14, 200), (34.45, 40.92, 175), (34.13, 42.38, 110),
                                   (33.64, 42.83, 55), (33.42, 43.3, 45)],
    "Tigris": [(37.91, 40.24, 580), (37.71, 41.41, 470), (37.33, 42.19, 370), (36.34, 43.13, 220),
               (34.6, 43.68, 105), (34.2, 43.87, 65), (33.33, 44.4, 34), (32.5, 45.83, 18),
               (31.84, 47.15, 8), (31.0, 47.43, 3)],
    "St Lawrence": [(44.2, -76.5, 74), (45.0, -74.7, 50), (45.5, -73.5, 10), (46.35, -72.5, 5),
                    (46.8, -71.2, 2), (47.5, -70.0, 0)],
    # The Godavari through the Papikonda gorge in the Eastern Ghats to its own delta
    # (without it the river spills west past Bhadrachalam into the Krishna's) (1.15.0).
    "Godavari, Papikonda": [(17.67, 80.89, 40), (17.58, 81.27, 35), (17.45, 81.45, 25), (17.25, 81.65, 15),
                            (17.0, 81.78, 10), (16.85, 81.95, 5), (16.7, 82.2, 0)],
    # The Krishna through the Nallamala hills past Srisailam and Nagarjunakonda to its delta
    # (without it the river turns south at Kurnool into the Penner) (1.15.0).
    "Krishna, Srisailam": [(15.95, 78.1, 210), (16.08, 78.87, 150), (16.4, 79.1, 120), (16.57, 79.31, 90),
                           (16.75, 79.9, 50), (16.51, 80.62, 15), (16.2, 80.95, 5), (15.85, 81.1, 0)],
}

# River heads on a divide narrower than a cell (1.15.0): the Western Ghats' crest is a few
# km from the Arabian Sea, so on a ~50 km grid the cell holding the source of the Deccan's
# great rivers drains west to the sea next door. Each: points from the source inland
# (lat, lon); water in each cell on the path goes on to the next one, and from the last
# downhill as usual. (A whole crest cell's runoff then goes east, where in truth the
# windward slope's goes west: the east-flowing rivers come out somewhat large.)
RIVER_HEADS = {
    "Kaveri, Talakaveri": [(12.38, 75.49), (12.46, 75.96), (12.42, 76.57)],
    "Krishna, Mahabaleshwar": [(17.92, 73.66), (17.95, 73.89), (17.29, 74.18), (16.86, 74.57), (16.55, 75.4)],
    "Godavari, Trimbak": [(19.93, 73.53), (20.0, 73.79), (19.88, 74.48), (19.48, 75.38), (19.15, 76.2)],
    "Tungabhadra, Gangamoola": [(13.24, 75.25), (13.93, 75.57), (14.51, 75.80)],
    # (1.16.0) Rivers the coarse relief sent to the wrong sea, along their real courses.
    # Western Europe: the upper Danube and the Inn ran north into the Main, the Rhine west
    # through Lorraine to the coast at Dunkirk, and the Rhone up the Saone into the Loire.
    "Danube, Swabia to Pressburg": [(48.1, 9.0), (48.4, 10.0), (48.76, 11.42), (49.02, 12.1), (48.57, 13.46),
                                    (48.3, 14.29), (48.2, 15.3), (48.2, 16.37), (48.14, 17.1)],
    "Inn": [(47.27, 11.4), (47.58, 12.17), (47.86, 12.12), (48.06, 12.23), (48.25, 12.9), (48.57, 13.46)],
    "Rhine, Basel to the sea": [(47.56, 7.6), (48.0, 7.6), (48.58, 7.8), (49.0, 8.35), (49.49, 8.45), (49.99, 8.27),
                                (49.97, 7.9), (50.15, 7.7), (50.36, 7.6), (50.73, 7.1), (50.94, 6.96), (51.23, 6.77),
                                (51.43, 6.76), (51.66, 6.62), (51.83, 6.25), (51.85, 5.87), (51.9, 5.2), (51.9, 4.5),
                                (51.98, 4.05)],
    "Moselle": [(49.12, 6.18), (49.36, 6.17), (49.6, 6.4), (49.75, 6.64), (50.0, 7.0), (50.15, 7.17), (50.36, 7.6)],
    "Meuse": [(48.76, 5.59), (49.16, 5.38), (49.7, 4.94), (50.14, 4.83), (50.47, 4.87), (50.63, 5.57),
              (50.85, 5.69), (51.19, 5.99), (51.37, 6.17), (51.7, 5.7), (51.7, 5.0), (51.6, 4.6)],
    "Seine": [(48.3, 4.08), (48.45, 3.5), (48.39, 2.95), (48.54, 2.66), (48.85, 2.35), (49.0, 2.0), (48.99, 1.72),
              (49.09, 1.48), (49.44, 1.1), (49.43, 0.5), (49.47, 0.15)],
    "Marne": [(48.8, 4.75), (48.96, 4.36), (49.04, 3.96), (49.05, 3.4), (48.96, 2.88), (48.85, 2.35)],
    "Oise and Aisne": [(49.3, 4.3), (49.38, 3.32), (49.42, 2.83), (49.26, 2.47), (49.0, 2.1)],
    "Rhone": [(46.2, 6.14), (45.95, 5.8), (45.8, 5.25), (45.76, 4.83), (45.52, 4.87), (44.93, 4.89), (44.56, 4.75),
              (43.95, 4.8), (43.68, 4.63), (43.4, 4.7)],
    "Saone": [(47.45, 5.6), (47.19, 5.39), (47.0, 5.15), (46.78, 4.85), (46.3, 4.83), (45.98, 4.75), (45.76, 4.83)],
    # The Three Parallel Rivers, ~30 km apart where they cut through the Hengduan ranges, all
    # ran into the Irrawaddy (and the upper Salween into the Brahmaputra). Nudged a little
    # apart so each keeps its own cells.
    "Jinsha (upper Yangtze)": [(29.9, 99.2), (29.0, 99.4), (28.24, 99.4), (27.6, 99.6), (26.87, 99.95), (27.2, 100.2),
                               (27.6, 100.5), (27.0, 100.85), (26.58, 101.7), (26.1, 102.2), (26.2, 102.8),
                               (26.9, 102.95), (27.6, 103.3), (28.26, 103.65), (28.64, 104.4), (29.0, 104.6)],
    "Lancang (upper Mekong)": [(31.2, 97.3), (30.3, 97.9), (29.6, 98.6), (29.0, 98.85), (28.4, 98.9), (27.5, 98.95),
                               (26.6, 99.25), (25.85, 99.35), (25.0, 99.75), (24.5, 100.1), (23.6, 100.6)],
    "Nu (Salween)": [(30.8, 95.6), (30.6, 96.3), (30.2, 97.2), (29.75, 97.6), (28.9, 98.1), (28.3, 98.2),
                     (27.74, 98.35), (26.9, 98.5), (25.97, 98.85), (24.98, 98.88), (24.0, 98.8), (23.42, 98.65),
                     (22.5, 98.45), (21.3, 98.05), (20.3, 97.95), (19.5, 97.75), (17.96, 97.72), (16.9, 97.63),
                     (16.48, 97.62)],
    # The West River ran out to the Gulf of Tonkin, not past Wuzhou to Canton.
    "West River (Pearl)": [(22.7, 108.2), (23.1, 109.0), (23.4, 110.08), (23.48, 111.3), (23.05, 112.46),
                           (22.9, 113.2), (22.6, 113.6)],
    # The Sao Francisco ran north to the Parnaiba's mouth; the Magdalena west to the Sinu's.
    "Sao Francisco, lower": [(-9.62, -42.08), (-9.43, -40.82), (-9.41, -40.5), (-8.75, -39.5), (-8.9, -38.6),
                             (-9.4, -38.21), (-9.62, -37.76), (-10.21, -36.84), (-10.5, -36.4)],
    "Magdalena, lower": [(9.2, -74.5), (9.24, -74.75), (9.79, -74.78), (10.25, -74.92), (11.0, -74.8), (11.1, -74.85)],
}

# Straits far narrower than a cell (1-30 km), which the grid shows as land closing off a
# sea. Each: points along the channel from sea to sea (lat, lon), and its width in km. The
# cells stay land, as a great river's banks do: people walk across, ships sail through
# (the field `strait_km`).
STRAITS = {
    "Bosporus": ([(41.5, 29.05), (40.8, 29.05)], 1.5),
    # The Sea of Marmara is land on a ~50 km grid too: one channel along it to the Dardanelles.
    "Marmara and Dardanelles": ([(40.75, 28.9), (40.75, 26.3)], 2.0),
    "Gibraltar": ([(35.95, -6.4), (35.95, -5.6), (36.0, -4.8)], 14.0),
    "Bab-el-Mandeb": ([(13.2, 42.9), (12.6, 43.35), (12.2, 43.7)], 26.0),
}


# ------------------------------------------------------------- trade goods
# Where Earth's valuable goods came from (1.8): [(lat, lon, radius_km, richness)].
GOODS = {
    "spices": [(-1.0, 128.0, 400, 1.0),      # the Moluccas (cloves)
               (-4.5, 130.0, 200, 1.0),      # the Banda islands (nutmeg, mace)
               (11.0, 76.0, 350, 0.9),       # Malabar (pepper, cardamom)
               (7.5, 80.7, 250, 0.9),        # Sri Lanka (cinnamon)
               (-2.0, 103.0, 500, 0.6)],     # Sumatra (pepper)
    "incense": [(16.5, 50.0, 450, 1.0),      # Dhofar and the Hadramawt (frankincense, myrrh)
                (10.0, 47.0, 450, 0.9)],     # the Horn (Punt)
    "ivory": [(0.0, 30.0, 2500, 0.9),        # Africa's savannas and forests
              (8.0, -5.0, 1200, 0.7),
              (20.0, 80.0, 1200, 0.6),       # India
              (15.0, 102.0, 900, 0.6)],      # mainland Southeast Asia
    "furs": [(60.0, 60.0, 2000, 1.0),        # the Russian and Siberian forests
             (60.0, 100.0, 2000, 1.0),
             (55.0, -95.0, 2000, 1.0),       # Canada
             (64.0, 20.0, 700, 0.7)],        # Scandinavia
    "amber": [(55.5, 20.0, 400, 1.0),        # the Baltic shore
              (56.0, 8.0, 200, 0.5)],        # Jutland
    # Prestige stones (1.20): what was carried farthest hand to hand before towns traded.
    "stones": [(36.6, 70.8, 150, 1.0),       # lapis lazuli: Badakhshan (Sar-i Sang)
               (29.3, 63.5, 120, 0.5),       # lapis: the Chagai hills
               (51.7, 103.5, 120, 0.5),      # lapis: south of Baikal
               (-30.5, -70.8, 120, 0.5),     # lapis: the Chilean Andes
               (21.8, 73.3, 220, 0.9),       # carnelian: Gujarat (Ratanpur, Khambhat)
               (36.4, 58.6, 130, 1.0),       # turquoise: Nishapur
               (29.0, 33.4, 110, 0.8),       # turquoise: Sinai (Serabit el-Khadim)
               (41.5, 64.0, 180, 0.6),       # turquoise: the Kyzylkum
               (35.4, -106.1, 250, 0.8),     # turquoise: Cerrillos, New Mexico
               (33.5, -110.5, 200, 0.6),     # turquoise: Arizona
               (36.5, 80.0, 280, 1.0),       # jade: Khotan and the Kunlun
               (52.5, 100.5, 220, 0.6),      # jade: the Sayan
               (40.3, 123.3, 110, 0.6),      # jade: Xiuyan, Liaoning
               (15.0, -89.5, 120, 1.0),      # jadeite: the Motagua valley
               (37.0, 137.8, 90, 0.6),       # jade: Itoigawa
               (-42.5, 171.5, 180, 0.8),     # pounamu: South Island
               (38.3, 34.5, 120, 1.0),       # obsidian: Cappadocia (Gollu Dag)
               (38.7, 42.3, 140, 0.9),       # obsidian: Nemrut and Van
               (40.4, 44.6, 140, 0.9),       # obsidian: Armenia
               (37.5, 22.9, 100, 0.9),       # obsidian: Melos, an islet at 800 px: set on the Argolid shore, where it landed (Franchthi)
               (38.0, 15.1, 90, 0.8),        # obsidian: Lipari, an islet: set on the facing Sicilian shore
               (39.8, 8.7, 80, 0.7),         # obsidian: Monte Arci, Sardinia
               (48.3, 21.4, 90, 0.7),        # obsidian: Tokaj
               (8.5, 39.0, 280, 0.8),        # obsidian: the Ethiopian Rift
               (-0.7, 36.3, 200, 0.8),       # obsidian: the Kenyan Rift
               (20.2, -98.7, 120, 1.0),      # obsidian: Pachuca
               (14.7, -90.4, 90, 0.8),       # obsidian: El Chayal
               (44.5, -110.8, 150, 0.6),     # obsidian: Yellowstone
               (-15.6, -71.6, 100, 0.7),     # obsidian: Chivay, Peru
               (-38.5, 176.2, 140, 0.6)],    # obsidian: Taupo
}

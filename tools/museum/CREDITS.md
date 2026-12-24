# Credits of the museum models

Every scan here is marked **CC0** by the Smithsonian itself (usage of the 3D file and of the record, both read from its Open Access API on 2026-12-24). The files come only from `3d-api.si.edu`. No human remains are among them. The model files are not in this repository: `python tools/museum/fetch.py` brings them and checks each against its SHA-256.

| Model | Title | Maker | Date (of a natural thing: when it was collected) | Museum, number | Record |
|---|---|---|---|---|---|
| `orchid`: the flower of an orchid | Lycaste virginalis | - | - | OFEO-SG, 2018-1177A | http://n2t.net/ark:/65665/ax72ac79eba-f8d2-4dc7-a8a9-62e5cf3f9712 |
| `fossil_dog`: the skull of a fossil dog; not a wolf and not a sabre-tooth | Mesocyon sp | - | 24 Jul 1882 | NMNHPALEO, V7916 | http://n2t.net/ark:/65665/3f5a9868e-6345-431a-bafc-bbb95f7a090c |
| `murex`: the shell of a Venus comb | Venus Comb Murex, Venus comb shell | - | - | NMNHEDUCATION, EO400213-DSP | http://n2t.net/ark:/65665/36925eda6-d5bb-40b9-be42-fd4cdb951eb6 |
| `mountain_burner`: a lidded incense burner in the shape of a mountain | Lidded incense burner (xianglu) with geometric decoration and narrative scenes | unknown | ca. 2nd century BCE; Early Western Han dynasty | NMAA, F1947.15a-b | https://asia.si.edu/object/F1947.15a-b/ |
| `gong_ewer`: a ritual wine ewer with animal masks | Ritual wine ewer (gong) with masks (taotie), dragons, and real animals | unknown | ca. 1100-1050 BCE; Probably late Shang dynasty, late Anyang period | NMAA, F1961.33a-b | https://asia.si.edu/object/F1961.33a-b/ |
| `trilobite`: a fossil trilobite in its stone | Psychopyge elegans Termier & Termier, 1950 | - | - | NMNHPALEO, PAL794205 | http://n2t.net/ark:/65665/38feef8a9-c39d-4a7c-a0bb-47fc82ca5f17 |
| `winged_guardian`: a kneeling winged guardian; shown whole and still | Kneeling winged monster | unknown | 550-577; Period of Division, Northern Qi dynasty | NMAA, F1916.345 | https://asia.si.edu/object/F1916.345/ |
| `sea_dragon`: a common sea dragon | Phyllopteryx taeniolatus | - | Dec 1874 | NMNHFISHES, 000000; Original Number : 20221; 111086 | http://n2t.net/ark:/65665/32f842a51-61e4-4555-bec0-393ef2b87e2b |

## Our own models

`skull.py`, `rose.py` and `leaf.py` build a human skull, a rose and a rose leaf out of rounded solids and curves. They are our own work: no scan, no photograph and no model of anybody else went into them. The skull is of nobody. Its proportions were set from general knowledge of anatomy, not from a published table, and `skull.py` prints them with the ranges it was held against.

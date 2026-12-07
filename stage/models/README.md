# Drum-onset model weights (separate licence)

The two JSON files in this folder are **trained model weights**: data, not program code.

| File | Used by |
|---|---|
| `drum_onsets_live.json` | `stage/audio.py`: the live kick / snare / hat detector (2,819 weights) |
| `drum_onsets_reference.json` | `stage/tools/soundcheck.py`: a larger offline version with look-ahead, used only to grade the live one |

**Licence: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0).**
https://creativecommons.org/licenses/by-nc-sa/4.0/

They are not covered by the AGPL licence of the program. They are loaded at run time if present. If you delete this
folder, EntheoLoom runs as before and only the Kick, Snare and Hat triggers go quiet.

## Why a different licence

The weights were fitted on two research datasets that allow non-commercial use only:

- **MDB Drums** (Southall, Wu, Lerch, Hockman, ISMIR 2017), CC BY-NC-SA 4.0.
  https://github.com/CarlSouthall/MDBDrums
- **IDMT-SMT-Drums V2** (Dittmar and Gärtner, DAFx 2014), CC BY-NC-ND 4.0.
  https://zenodo.org/records/7544164

No audio and no annotations from either dataset are in this repository. Do not use these weights in a commercial
product. Whether trained weights count as a derivative of training audio is legally unsettled; if you are a rights
holder and object to these files being published, open an issue and they will be withdrawn or retrained.

To use EntheoLoom commercially, retrain on data that permits it (for example E-GMD or Slakh2100, both CC BY 4.0)
with `python -m stage.tools.drumeval train`, which prints new weights in the same JSON shape.

Model card, training details and evaluation: https://huggingface.co/Solshine/tiny-drum-onset-detector

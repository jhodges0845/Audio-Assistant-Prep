# Speech clarity after spectral correction

The listener heard little difference between the one-pass and two-pass versions in either direction and still heard some muffling. Use the simpler one-pass version as the control. No preference between them was implied.

## Listening key

1. Previous take 2, one correction pass with the preferred high-pass filter
2. Direction-specific EQ learned from training speech
3. Same EQ with extra emphasis on brief high-frequency attacks, compensated for average band power
4. Timing reference that requires the matching target recording

Takes 1–3 use only the source and previously fitted parameters. Compare “opponents” and “excited” for clarity, particularly whether sibilants become harsh or the vowels still sound covered. A boost is not evidence of restored detail.

## Method

Fit six offsets separately for each direction from every fifteenth entry in the fixed training list (32 pairs). Measure the median difference in relative band energy between the natural training target and the one-pass conversion. Clip offsets to ±5 dB and limit upper-band cuts to 1 dB. Interpolate gains across frequency. The neural profiles and pitch trajectory remain fixed.

For take 3, detect short rises above 1.8 kHz in the original recording and compare their relative strength with the conversion. Emphasize those frames by up to 6 dB. Estimate and compensate the average power increase using interpolated band offsets. This is approximate and requires the full clip. These events are acoustic proxies for consonant attacks. The pilot omitted the final compensation and overshot the 1.8–3.2 kHz band by 2.07 and 2.39 dB on average. Its measurements are in presence_pilot.csv. To replay that pilot, omit the compensation block from knots initialization through enhanced rescaling.

Band MAE is the mean absolute difference of six whole-clip relative power levels in dB versus the timing reference. Band boundaries are 0, 300, 900, 1800, 3200, 5200 and 8000 Hz. Each delta column is signed relative to the reference. The envelope metric uses the previous frame-wise centered 52-band measure. The evaluation set is reused and informed design choices. The listener reported possible improvement on 2 and 3 with residual muffling. See the [articulation test](articulation.md).

## Results

| Direction | Version | Band MAE | Envelope error |
|---|---|---:|---:|
| Deep to bright | Control | 2.50 | 5.04 |
| Deep to bright | EQ | 1.83 | 5.33 |
| Deep to bright | EQ and attacks | 1.87 | 5.50 |
| Bright to deep | Control | 3.12 | 4.70 |
| Bright to deep | EQ | 1.43 | 4.95 |
| Bright to deep | EQ and attacks | 1.41 | 4.95 |

Averages over 16 sentences per direction. Overall band balance improved, but both changes increased frame-wise envelope error on all 32 conversions. No default changed. The b0460 control and target match the normalized prior takes 2 and 4 above 0.99999999 correlation. The difference between new takes 2 and 3 is subtle. Prioritize comparing 1 and 2.

## Replay

Use the natural.md environment and trained profiles from the disposable workspace.

```bash
python "$study/presence.py"
python "$study/presence_eval.py"
python "$study/check_presence.py"
diff -u "$study/presence.csv" presence.csv
```

The checker also runs on the committed CSVs from this directory.

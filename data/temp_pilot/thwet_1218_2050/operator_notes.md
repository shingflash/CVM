# Operator notes — thwet_1218_2050

- 2026-12-18 wet-hand test: 2 min wet hand near the board + 2 min observation.
- After the capture, operator clarified the hand was only held over the board, **not over the AHT20 sensor**.
- AHT20 is U8 at the lower-left corner (below PMOD1, above the lower-left mounting hole); AP3216C is U7 near the top-left of the LED ring, about 35 mm away. PS response confirms hand near U7/board, not AHT20 coverage.
- Therefore this run is **not a valid wet-hand response test for the AHT20** and must be repeated with the hand directly over U8.
- Raw sensor data remain valid for what they are: AHT20 readings while a wet hand was near the board but not necessarily over the sensor.

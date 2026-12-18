# Operator notes — thpilot_1218_2028

- 2026-12-18, valid pilot; firmware v6 sensor-only (LED off).
- After capture, operator reported:
  - Blow action round 1: light blowing (轻吹).
  - Blow action rounds 2 and 3: huffing/warm exhale with open mouth (哈气).
  - Therefore the three "blow" phases were not the same action; rounds 2/3 are the strong-signal condition and still need a third repeat.
- Operator confirmed the wet-hand condition really was performed with wet hands, and pointed out that evaporation may be delayed. With only a 15 s action + 40 s recovery (and preceding huffing/humidity tail), the wet-hand response cannot be judged negative from this pilot. A dedicated long-tail wet-hand test is required.
- After the follow-up 2 min test, operator clarified that the hand was only held over the board, not specifically over the AHT20 sensor. The AHT20 is U8 at the lower-left corner (below PMOD1, above the lower-left mounting hole); the AP3216C is U7 near the top-left of the LED ring, about 35 mm away. Therefore the hand-action (dry/cup/wet) null results in this pilot are not reliable evidence about AHT20 responses; a redo with the hand directly over U8 is required. The haqi/blow result is not affected by this location issue.
- Wet-hand method (tap water vs towel, exact distance/wipe) not yet recorded; follow-up needed.
- Capture was closed during the final recovery of round 3; all 12 action phases were completed.
- The earlier 20:26 capture (thpilot_1218_2030) was aborted by a script sync-field bug and is not part of this pilot.

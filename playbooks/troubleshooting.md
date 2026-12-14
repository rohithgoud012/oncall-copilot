# Troubleshooting (property outage or slow/no internet)
- Scope first: whole property, one floor/IDF, one room, or one device? Since when? Anything changed (power, move, new gear)?
- Then follow the triage order in the NOC stack notes, L1 to L7, one check at a time.
- Typical splits: all rooms down -> gateway/WAN/uplink; one IDF or floor -> uplink, trunk or switch power; one room -> port, cable, AP or PoE; portal not showing -> L7 redirect/DHCP.
- Give the caller one physical action at a time with what to look for, and wait for the result.
- Read-only checks first; ask the contact's OK before reboot, port bounce or config change.
- Record every step done so nothing is repeated.
- Two obvious steps failed: flag needs_deeper.

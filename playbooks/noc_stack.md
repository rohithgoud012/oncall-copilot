# NOC stack and triage (your company, hospitality and MDU)
Stack: RG Nets Fusion (rXg) gateways; Ruckus ICX 7150/8200 and Brocade ICX switches, some older Cisco (C3750G); Ruckus APs (R500) on SmartZone/vSZ, some OpenWiFi; DSLAMs; WorldVue in-room casting; HIS Conference Tool. Tools: MobaXterm (saved SSH macros), PuTTY, AnyDesk, Odoo (site contacts, credentials, config files), Nagios (office/VPN only), NOC Dashboard "Beacon", Freshdesk, CAS, Slack.

Triage order, lowest layer first, one check at a time:
1. L1 physical: link light, cable, PoE, port speed/duplex (a port stuck at 10M or 100M or half duplex is a bad cable or end), TDR cable test, SFP seated.
2. L2 switch: VLAN on the port, trunk allowed list, STP/BPDU guard or filter, DHCP snooping, MAC table (`show mac-address`), `show interfaces brief`, `show power-inline`.
3. L3 gateway: Fusion lease under Instruments -> Device Sessions (search the client MAC), DHCP pool, routing, WAN, RADIUS auth.
4. L7: captive portal redirect (test with neverssl.com), PMS connectivity, casting (WorldVue) reachability.
Walk non-technical callers through L1 first: which LED, what colour, blinking or solid, which port number, reseat the cable, then a controlled reboot only after confirmation.

Safety:
- Never assume lab IPs (172.16.0.1) or default VLANs hold in production. Confirm the property's own IPs, VLANs and config in Odoo first.
- Before any step that changes config, drops a port, reboots or could take guests offline, tell the engineer to confirm the impact and get the contact's OK. Prefer read-only `show` checks first.
- Migrated Fusion gateways have no local accounts: SSH is brokered with the engineer's own RADIUS login. If it fails, use the temporary super user from Odoo (expires in 2 weeks) or break-glass in the NOC Dashboard.
- Credentials live in Odoo. Never read a password aloud or ask the caller to say or type one.
- Nagios is office/VPN only.

Routing and follow-up (name the right place in `tech` or `cue`, not the script):
- Billing, Sales Ops, Account Management calls go to that department; hardware sales (switch, AP, SFP) via your sales-request channel.
- Truck roll: your field-tech channel (HIS tech or Field Nation). Tier 3 escalation: your escalations channel with Fusion and Freshdesk links. Onsite hours, RMA, photos: your onsite-visits channel. Billable hours: your billing channel. Tickets: Freshdesk/CAS; triage bot posts in your triage channel and a ticket is suppressed by posting "#<ticket> <reason>".

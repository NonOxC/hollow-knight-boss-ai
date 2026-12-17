# HKBridge: real-game agent bridge

- `HKBridge/`: a Hollow Knight Modding API mod.
  - Every frame of a Godhome boss fight, it streams the game state to `127.0.0.1:47228`.
  - It injects an external agent's held buttons through InControl (a hook on `PlayerAction.UpdateBindings`), so the
    knight receives exactly what a controller would send.
  - **F9** in game toggles agent control. Agent buttons are released if no command arrives for 0.25 s.
- `hkbridge_client.py`: the Python client.
- `smoke_test.py`: checks the stream rate, the command latency, and a scripted input sequence, and logs everything.

**Install** (copies the dll into `hollow_knight_Data/Managed/Mods/HKBridge`):
    dotnet build HKBridge -c Release -p:Install=true

**Test:** start Hollow Knight, enter any Godhome boss fight, then from `aa228-research`:
    python bridge/smoke_test.py

# OnCall Copilot

Windows desktop side panel for real-time dual-channel call transcription (`client` speaker loopback + `engineer` microphone) powered by **ElevenLabs Scribe Realtime** (`scribe_v2_realtime`).

## Quick Start (From Source)

1. **Clone the repository:**
   ```powershell
   git clone [https://github.com/rohithgoud012/oncall-copilot.git](https://github.com/rohithgoud012/oncall-copilot.git)
   cd oncall-copilot
   ```

2. **Create a virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\python -m pip install -e .
   ```

3. **Set your ElevenLabs API key:**
   ```powershell
   setx ELEVENLABS_API_KEY "your-key-here"
   ```
   *(Reopen your terminal after running `setx` so the environment variable loads.)*

4. **Start the panel:**
   ```powershell
   .venv\Scripts\python -m oncall_copilot
   ```

All call transcripts and session logs save automatically to `Downloads\oncall-transcribes\calls\`.

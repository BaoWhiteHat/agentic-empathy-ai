# Development and deployment

Use the [root README](../README.md) for setup and offline checks. The browser API base defaults to `http://localhost:8000`. Configure `NEXT_PUBLIC_API_URL` before the frontend build. The backend uses the comma-separated `SOULMATE_ALLOWED_ORIGINS` list at startup. The default local origin is `http://localhost:3000`.

Deploy the backend behind HTTPS and set `SOULMATE_COOKIE_SECURE=true` when using cookies over TLS. The built-in token registry is intended for a controlled research deployment. Separate accounts require separate high-entropy tokens. An external deployment needs independent identity, abuse controls and operational review. An API process owns its cached runtime and local hardware subprocess. Use a single worker when controlling one physical companion.

Use `npm run build --prefix frontend` then `npm run start --prefix frontend` for a production-mode web process. Serve HTTPS for remote microphone access. The reverse proxy must forward WebSocket upgrades. Set `SOULMATE_KNOWLEDGE_DB` explicitly so process working directories do not select a different Chroma store.

## Hardware and voice

Flash [the ESP32 sketch](../esp32/soulmate_speaker/soulmate_speaker.ino) with the Arduino ESP32 board package and a board that supports the sketch's I2S wiring. Review the pin definitions in the sketch before connecting the amplifier. Configure `ESP32_PORT` and `COMPANION_USER_ID` in the backend environment. Launch with `uv run --locked python backend/soulmate_voice.py`. Press Space to start or stop recording and Q to quit. Server microphone capture requires PortAudio, such as libportaudio2 on Debian and Ubuntu, and an available input device. Use the environment template for optional voice provider settings.

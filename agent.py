import asyncio
import os
import numpy as np
from dotenv import load_dotenv

from livekit.agents import AutoSubscribe, JobContext, WorkerOptions, cli, tts
# CORRECT IMPORT FOR 0.12.1
from livekit.agents.pipeline import VoicePipelineAgent 
from livekit.plugins import deepgram, openai, silero
from kokoro_onnx import Kokoro

load_dotenv()

# --- KEYS ---
os.environ["LIVEKIT_URL"] = "ws://localhost:7880"
os.environ["LIVEKIT_API_KEY"] = "devkey"
os.environ["LIVEKIT_API_SECRET"] = "secret"
# Add real keys here if .env is missing
# os.environ["DEEPGRAM_API_KEY"] = "..." 
# os.environ["GROQ_API_KEY"] = "..." 

# --- KOKORO ADAPTER ---
class LocalKokoroTTS(tts.TTS):
    def __init__(self):
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=24000,
            num_channels=1,
        )
        self.kokoro = Kokoro("kokoro-v0_19.onnx", "voices.bin")
        self.voice = "af_sarah" 

    def synthesize(self, text: str) -> "ChunkedStream":
        return ChunkedStream(self.kokoro, text, self.voice)

class ChunkedStream(tts.ChunkedStream):
    def __init__(self, kokoro_instance, text, voice):
        super().__init__()
        self.kokoro = kokoro_instance
        self.text = text
        self.voice = voice

    async def _main_loop(self):
        try:
            samples, sample_rate = await asyncio.to_thread(
                self.kokoro.create,
                self.text,
                voice=self.voice,
                speed=1.0,
                lang="en-us"
            )
            pcm_data = (samples * 32767).astype(np.int16).tobytes()
            
            self._event_ch.send_nowait(
                tts.SynthesizedAudio(
                    request_id="id_123",
                    segment_id="seg_123",
                    frame=tts.AudioFrame(
                        data=pcm_data,
                        sample_rate=sample_rate,
                        num_channels=1,
                        samples_per_channel=len(samples)
                    )
                )
            )
        except Exception as e:
            print(f"Error in TTS generation: {e}")
        finally:
            self._event_ch.close()

# --- ENTRYPOINT ---
async def entrypoint(ctx: JobContext):
    print(f"\n\nDEBUG: 🚀 Job Received! Connecting to room: {ctx.job.room.name}\n\n")
    
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)

    agent = VoicePipelineAgent(
        vad=silero.VAD.load(),
        stt=deepgram.STT(api_key=os.getenv("DEEPGRAM_API_KEY")),
        llm=openai.LLM.with_groq(
            model="llama3-8b-8192",
            api_key=os.getenv("GROQ_API_KEY")
        ),
        tts=LocalKokoroTTS(),
    )

    await agent.start(ctx.room)
    print("DEBUG: Agent started. Speaking greeting...")
    await agent.say("System online. I am connected.", allow_interruptions=True)

if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
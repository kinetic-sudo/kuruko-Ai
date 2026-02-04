import asyncio
import os
import numpy as np
from dotenv import load_dotenv

from livekit.agents import AutoSubscribe, JobContext, WorkerOptions, cli, tts
from livekit.agents.pipeline import VoicePipelineAgent 
from livekit.agents.llm import ChatContext, ChatMessage
from livekit.plugins import deepgram, openai, silero
from livekit import rtc
from kokoro_onnx import Kokoro

load_dotenv()

# --- KEYS ---
os.environ["LIVEKIT_URL"] = "ws://localhost:7880"
os.environ["LIVEKIT_API_KEY"] = "devkey"
os.environ["LIVEKIT_API_SECRET"] = "secret"

# --- MOCKED CONTEXT ---
USER_CONTEXT = {
    "subject": "Computer Science",
    "topic": "Database Cursors",
    "style": "Socratic",
    "conversation_history": [
       {"role": "assistant", "content": "Hello! Let's talk about databases."},
       {"role": "user", "content": "Tell me about offset pagination."},
       {"role": "assistant", "content": "Offset pagination uses a skip and limit approach."},
       {"role": "user", "content": "What is the alternative?"},
       {"role": "assistant", "content": "Cursor-based pagination is the efficient alternative."}
    ]
}

# --- KOKORO ADAPTER (FIXED) ---
class LocalKokoroTTS(tts.TTS):
    def __init__(self):
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=24000,
            num_channels=1
        )
        self.kokoro = Kokoro("kokoro-v0_19.onnx", "voices.bin")
        self.voice = "af_sarah"

    def synthesize(self, text: str, *, conn_options=None) -> "KokoroChunkedStream":
        return KokoroChunkedStream(
            tts_instance=self,
            text_input=text,
            kokoro_model=self.kokoro,
            voice_id=self.voice,
            conn_options=conn_options
        )


class KokoroChunkedStream(tts.ChunkedStream):
    def __init__(
        self,
        tts_instance: tts.TTS,
        text_input: str,
        kokoro_model,
        voice_id: str,
        conn_options
    ):
        super().__init__(tts=tts_instance, input_text=text_input, conn_options=conn_options)
        self.kokoro_model = kokoro_model
        self.voice_id = voice_id

    async def _run(self) -> None:
        try:
            # Generate audio using Kokoro
            samples, sample_rate = await asyncio.to_thread(
                self.kokoro_model.create,
                self._input_text,
                voice=self.voice_id,
                speed=1.0,
                lang="en-us"
            )
            
            # Convert to PCM format
            pcm_data = (samples * 32767).astype(np.int16).tobytes()
            
            # Create audio frame using rtc.AudioFrame
            frame = rtc.AudioFrame(
                data=pcm_data,
                sample_rate=sample_rate,
                num_channels=1,
                samples_per_channel=len(samples)
            )
            
            # Send synthesized audio using the event channel
            audio = tts.SynthesizedAudio(
                request_id="",
                segment_id="",
                frame=frame
            )
            
            self._event_ch.send_nowait(audio)
            
        except Exception as e:
            print(f"[KOKORO TTS ERROR] {e}")
            import traceback
            traceback.print_exc()
        finally:
            # Close the event channel
            self._event_ch.close()

# --- LOGIC ---
def configure_assistant_logic(subject, topic, style, history):
    first_message = f"Hello! Let's start our session on {topic}. What would you like to explore?"
    is_resumed = len(history) > 0
    
    if is_resumed:
        first_message = f"Welcome back! Last time we were discussing {topic}. Let me quickly recap where we left off and continue from there."

    resumed_instructions = f"""This is a RESUMED session.
    MANDATORY:
    1. Acknowledge what was discussed last time.
    2. Provide a brief 2-3 sentence summary.
    3. Ask a question to continue the flow.
    """ if is_resumed else "This is a NEW session. Start fresh."

    system_content = f"""You are a knowledgeable tutor teaching {topic} in {subject}.
    Style: {style}
    Instructions:
    {resumed_instructions}
    Keep responses short (2-3 sentences) for voice.
    """

    chat_ctx = ChatContext()
    chat_ctx.append(role="system", text=system_content)

    if is_resumed:
        print(f"DEBUG: Injecting {len(history)} past messages.")
        for msg in history:
            role_str = "user" if msg['role'] == 'user' else "assistant"
            chat_ctx.append(role=role_str, text=msg['content'])
        chat_ctx.append(role="user", text="Please continue from where we left off.")

    return chat_ctx, first_message

# --- ENTRYPOINT ---
async def entrypoint(ctx: JobContext):
    print(f"\nDEBUG: 🚀 Job Received! Connecting to room: {ctx.job.room.name}")

    initial_chat_ctx, hello_message = configure_assistant_logic(
        subject=USER_CONTEXT["subject"],
        topic=USER_CONTEXT["topic"],
        style=USER_CONTEXT["style"],
        history=USER_CONTEXT["conversation_history"]
    )
    
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)

    participant = await ctx.wait_for_participant()

    agent = VoicePipelineAgent(
        vad=silero.VAD.load(),
        stt=deepgram.STT(api_key=os.getenv("DEEPGRAM_API_KEY")),
        llm=openai.LLM.with_groq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY")),
        tts=LocalKokoroTTS(),
        chat_ctx=initial_chat_ctx
    )

    agent.start(ctx.room, participant)
    
    # Give the audio pipeline a moment to fully initialize
    await asyncio.sleep(0.5)
    
    print(f"DEBUG: Agent starting conversation with {participant.identity}")
    # Don't allow interruptions for the initial greeting
    await agent.say(hello_message, allow_interruptions=False)

if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
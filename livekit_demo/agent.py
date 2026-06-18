import logging

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    cli,
)
from livekit.plugins import openai

logger = logging.getLogger("agent")

load_dotenv(".env.local")


class MyAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="친절하게 대답하는 도우미가 되세요.",
        )

    async def on_enter(self) -> None:
        # 세션에 에이전트가 합류하면 먼저 인사한다.
        self.session.say("안녕! 반가워! 무엇을 도와줄까?")


# 1.6 부터는 WorkerOptions(entrypoint_fnc=...) 대신
# AgentServer + @server.rtc_session 데코레이터로 진입점을 등록한다.
server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext):
    # 모든 로그 항목에 room 이름을 함께 남긴다.
    ctx.log_context_fields = {"room": ctx.room.name}

    # STT(귀) → LLM(뇌) → TTS(입) 음성 파이프라인.
    # VAD 는 사용자의 발화 시작/끝을 감지한다.
    session = AgentSession(
        stt=openai.STT(language="ko"),
        llm=openai.LLM(model="gpt-4o-mini"),
        tts=openai.TTS(voice="alloy"),
        # VAD(발화 시작/끝 감지)는 1.6 부터 AgentSession 이 silero 를 기본 번들로 제공하므로
        # 따로 지정하지 않는다. (끄려면 vad=None, 커스터마이즈는 inference.VAD(model="silero", ...))
        # 사용자의 발화가 끝나기 전에 LLM 응답을 미리 생성해 체감 지연을 줄인다.
        preemptive_generation=True,
        # 발화 종료(turn)를 모델로 더 정확히 감지하려면 LiveKit Cloud turn detector 를 쓸 수 있다:
        #   from livekit.agents import inference, TurnHandlingOptions
        #   turn_handling=TurnHandlingOptions(turn_detection=inference.TurnDetector())
        # (로컬 turn_detector 플러그인은 1.6 에서 deprecated 됐다.)
        # 여기서는 VAD 만으로 단순하게 시작한다.
    )

    # 파이프라인을 먼저 준비(start)한 뒤 룸에 접속한다.
    await session.start(
        agent=MyAgent(),
        room=ctx.room,
    )
    await ctx.connect()


def main() -> None:
    """애플리케이션 메인 함수 (pyproject 의 `start` 스크립트 진입점)."""
    cli.run_app(server)


if __name__ == "__main__":
    main()

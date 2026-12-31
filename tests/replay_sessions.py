import sys
import json
import asyncio
from pathlib import Path
from typing import Dict, Any, List

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

from friday_core.database import run_db_sync, async_session_maker, Message
from friday_core.orchestrator import ConversationOrchestrator
from friday.config import load as load_config


class MockToolRegistry:
    """Mock Tool Registry that returns recorded outputs instead of executing tools on system."""
    def __init__(self, recorded_tool_outputs: List[Dict[str, Any]]):
        self.recorded = recorded_tool_outputs
        self.call_count = 0
        self.executed_calls = []

    async def execute_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        self.executed_calls.append({"name": name, "arguments": arguments})
        if self.call_count < len(self.recorded):
            res = self.recorded[self.call_count]
            self.call_count += 1
            return res.get("output", f"mock success for {name}")
        return f"mock default success for {name}"


async def replay_session(session_id: str) -> Dict[str, Any]:
    """Retrieve historical turns for a session from database, mock execution, and verify consistency."""
    from sqlalchemy import select

    print(f"[*] Loading messages for session: {session_id}")
    async with async_session_maker() as session:
        # Load user and assistant turns chronologically
        stmt = (
            select(Message)
            .where(Message.session_id == session_id)
            .order_by(Message.created_at.asc())
        )
        res = await session.execute(stmt)
        messages = res.scalars().all()

    if not messages:
        print(f"[-] No messages found for session: {session_id}")
        return {"accuracy": 0.0, "total_turns": 0, "status": "no_messages"}

    cfg = load_config()
    orchestrator = ConversationOrchestrator(cfg=cfg)

    total_turns = 0
    correct_turns = 0

    user_turn_input = None
    original_assistant_response = None
    recorded_tool_calls = []

    # Simple sequential parser of user prompts vs expected tool/text outcomes
    for msg in messages:
        if msg.role == "user":
            user_turn_input = msg.content
        elif msg.role == "assistant" and user_turn_input:
            total_turns += 1
            original_assistant_response = msg.content

            # Retrieve any tools recorded in message metadata
            recorded_tools = []
            if msg.metadata_ and "tool_calls" in msg.metadata_:
                recorded_tools = msg.metadata_["tool_calls"]

            print(f"[Turn {total_turns}] Replaying prompt: '{user_turn_input[:60]}...'")
            print(f"      - Expected {len(recorded_tools)} tool call(s)")

            # Override the tool registry with our mock registry containing recorded outputs
            mock_registry = MockToolRegistry(recorded_tools)
            orchestrator.tools = mock_registry

            # Run orchestrator turn
            try:
                response = await orchestrator.process_turn(
                    user_message=user_turn_input,
                    session_id=session_id,
                    source="replay_test"
                )

                # Check consistency: Did we trigger the correct number of tools?
                if len(mock_registry.executed_calls) == len(recorded_tools):
                    tool_match = True
                    for exec_call, rec_call in zip(mock_registry.executed_calls, recorded_tools):
                        if exec_call["name"] != rec_call.get("name"):
                            tool_match = False
                            break
                    if tool_match:
                        correct_turns += 1
                        print(f"      [+] Turn matched tool execution profile!")
                    else:
                        print(f"      [-] Tool mismatch. Executed: {[c['name'] for c in mock_registry.executed_calls]}, Expected: {[c.get('name') for c in recorded_tools]}")
                else:
                    print(f"      [-] Tool count mismatch. Executed: {len(mock_registry.executed_calls)}, Expected: {len(recorded_tools)}")

            except Exception as e:
                print(f"      [-] Turn execution failed: {e}")

            # Reset turn states
            user_turn_input = None
            original_assistant_response = None

    accuracy = (correct_turns / total_turns * 100.0) if total_turns > 0 else 100.0
    print(f"\n[*] Replay completed. Accuracy: {accuracy:.2f}% ({correct_turns}/{total_turns} turns matched)")
    return {"accuracy": accuracy, "total_turns": total_turns, "correct_turns": correct_turns}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Replay real Friday conversation sessions.")
    parser.add_argument("--session", required=True, type=str, help="UUID of session to replay.")
    args = parser.parse_args()

    loop = asyncio.get_event_loop()
    loop.run_until_complete(replay_session(args.session))

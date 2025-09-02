import asyncio
import websockets

async def test_ws():
    async with websockets.connect(
        "wss://api.assemblyai.com/v2/realtime/ws?sample_rate=16000",
        extra_headers={"Authorization": "test"}
    ) as ws:
        print("Connected!")

asyncio.run(test_ws())
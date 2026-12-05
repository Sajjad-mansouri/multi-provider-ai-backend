from collections.abc import AsyncIterator

import httpx


async def iter_sse_data(response: httpx.Response) -> AsyncIterator[str]:
    data_lines: list[str] = []

    async for line in response.aiter_lines():
        if not line:
            if data_lines:
                yield "\n".join(data_lines)
                data_lines.clear()

            continue

        if line.startswith(":"):
            continue

        if line.startswith("data:"):
            data = line[5:]

            if data.startswith(" "):
                data = data[1:]

            data_lines.append(data)

    if data_lines:
        yield "\n".join(data_lines)

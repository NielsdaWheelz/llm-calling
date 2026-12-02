import asyncio

import pytest

from provider_runtime.agent_runtime._claude_daemon import (
    ProfileBusy,
    lock_profile,
    wait_for_profile,
)
from provider_runtime.agent_runtime.errors import LaunchRefused


async def test_resume_holds_an_exclusive_profile_lock_until_exit(tmp_path):
    async def resume():
        async with wait_for_profile(tmp_path, asyncio.Event()):
            with pytest.raises(ProfileBusy):
                with lock_profile(tmp_path):
                    pytest.fail("another operation took the same lock")

    with lock_profile(tmp_path):
        waiting = asyncio.create_task(resume())
        await asyncio.sleep(0)
        assert not waiting.done()
    await asyncio.wait_for(waiting, timeout=1)


async def test_resume_does_not_enter_after_profile_wait_expires(tmp_path):
    with lock_profile(tmp_path):
        with pytest.raises(ProfileBusy):
            async with wait_for_profile(tmp_path, asyncio.Event(), timeout=0.02):
                pytest.fail("resume entered before the lock was released")


async def test_stopping_worker_does_not_take_a_newly_released_profile(tmp_path):
    stopping = asyncio.Event()

    async def resume():
        async with wait_for_profile(tmp_path, stopping):
            pytest.fail("stopping worker entered the lock")

    with lock_profile(tmp_path):
        waiting = asyncio.create_task(resume())
        await asyncio.sleep(0)
        assert not waiting.done()
        stopping.set()
    with pytest.raises(LaunchRefused, match="launch_cancelled"):
        await asyncio.wait_for(waiting, timeout=1)

package com.wolffsmod.waterwildlife.platform;

import net.minecraft.gametest.framework.GameTestHelper;
import net.minecraft.server.level.ServerPlayer;

/** Players without a client, for the game tests. */
public final class TestPlayers
{
    private TestPlayers()
    {}

    public static ServerPlayer join(GameTestHelper helper)
    {
        return helper.makeMockServerPlayerInLevel();
    }
}

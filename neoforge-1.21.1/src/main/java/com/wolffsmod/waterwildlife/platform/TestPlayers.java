package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;

import net.minecraft.gametest.framework.GameTestHelper;
import net.minecraft.server.level.ServerPlayer;

/** Players without a client, for the game tests. */
public final class TestPlayers
{
    private TestPlayers()
    {}

    public static boolean hasAdvancement(ServerPlayer player, String name)
    {
        return player.getAdvancements().getOrStartProgress(player.server.getAdvancements().get(WaterWildlife.id(name))).isDone();
    }

    public static ServerPlayer join(GameTestHelper helper)
    {
        return helper.makeMockServerPlayerInLevel();
    }
}

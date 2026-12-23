package com.wolffsmod.waterwildlife.platform;

import com.mojang.authlib.GameProfile;
import com.wolffsmod.waterwildlife.WaterWildlife;
import io.netty.channel.embedded.EmbeddedChannel;

import net.minecraft.gametest.framework.GameTestHelper;
import net.minecraft.network.Connection;
import net.minecraft.network.protocol.PacketFlow;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;

import java.util.UUID;

/** Players without a client, for the game tests. */
public final class TestPlayers
{
    private TestPlayers()
    {}

    public static boolean hasAdvancement(ServerPlayer player, String name)
    {
        return player.getAdvancements().getOrStartProgress(player.server.getAdvancements().getAdvancement(WaterWildlife.id(name))).isDone();
    }

    /** Vanilla's own mock player has a connection without a channel, on which Forge's login fails. */
    public static ServerPlayer join(GameTestHelper helper)
    {
        ServerLevel level = helper.getLevel();
        ServerPlayer player = new ServerPlayer(level.getServer(), level, new GameProfile(UUID.randomUUID(), "test-mock-player"))
        {
            @Override
            public boolean isSpectator()
            {
                return false;
            }

            @Override
            public boolean isCreative()
            {
                return true;
            }
        };
        Connection connection = new Connection(PacketFlow.SERVERBOUND);
        new EmbeddedChannel(connection);
        level.getServer().getPlayerList().placeNewPlayer(connection, player);
        return player;
    }
}

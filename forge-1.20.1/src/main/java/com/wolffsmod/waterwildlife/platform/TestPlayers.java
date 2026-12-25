package com.wolffsmod.waterwildlife.platform;

import com.mojang.authlib.GameProfile;
import com.wolffsmod.waterwildlife.WaterWildlife;
import io.netty.channel.embedded.EmbeddedChannel;

import net.minecraft.gametest.framework.GameTestHelper;
import net.minecraft.network.Connection;
import net.minecraft.network.protocol.PacketFlow;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.level.GameRules;
import net.minecraft.world.level.GameType;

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
        return join(level, player);
    }

    /** One that animals are afraid of: those of vanilla say that they are in creative mode, whatever their game mode. */
    public static ServerPlayer joinInSurvival(GameTestHelper helper)
    {
        return joinInSurvival(helper.getLevel());
    }

    public static ServerPlayer joinInSurvival(ServerLevel level)
    {
        ServerPlayer player = join(level, new ServerPlayer(level.getServer(), level, new GameProfile(UUID.randomUUID(), "test-survival-player")));
        player.setGameMode(GameType.SURVIVAL);
        return player;
    }

    private static ServerPlayer join(ServerLevel level, ServerPlayer player)
    {
        Connection connection = new Connection(PacketFlow.SERVERBOUND);
        new EmbeddedChannel(connection);
        level.getServer().getPlayerList().placeNewPlayer(connection, player);
        // Unlike NeoForge's, Forge's test world lets vanilla mobs appear around a player.
        level.getGameRules().getRule(GameRules.RULE_DOMOBSPAWNING).set(false, level.getServer());
        return player;
    }
}

package com.wolffsmod.waterwildlife.platform;

import com.mojang.authlib.GameProfile;
import com.wolffsmod.waterwildlife.WaterWildlife;
import io.netty.channel.embedded.EmbeddedChannel;

import net.minecraft.gametest.framework.GameTestHelper;
import net.minecraft.network.Connection;
import net.minecraft.network.protocol.PacketFlow;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.server.network.CommonListenerCookie;
import net.minecraft.world.level.GameType;

import java.util.UUID;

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

    /** One that animals are afraid of: those of vanilla say that they are in creative mode, whatever their game mode. */
    public static ServerPlayer joinInSurvival(GameTestHelper helper)
    {
        return joinInSurvival(helper.getLevel());
    }

    public static ServerPlayer joinInSurvival(ServerLevel level)
    {
        CommonListenerCookie cookie = CommonListenerCookie.createInitial(new GameProfile(UUID.randomUUID(), "test-survival-player"), false);
        ServerPlayer player = new ServerPlayer(level.getServer(), level, cookie.gameProfile(), cookie.clientInformation());
        Connection connection = new Connection(PacketFlow.SERVERBOUND);
        new EmbeddedChannel(connection);
        level.getServer().getPlayerList().placeNewPlayer(connection, player, cookie);
        player.setGameMode(GameType.SURVIVAL);
        return player;
    }
}

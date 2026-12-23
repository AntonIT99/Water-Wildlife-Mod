package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.client.WildlifeClient;
import io.netty.buffer.ByteBuf;
import net.neoforged.neoforge.network.PacketDistributor;
import net.neoforged.neoforge.network.event.RegisterPayloadHandlersEvent;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.codec.ByteBufCodecs;
import net.minecraft.network.codec.StreamCodec;
import net.minecraft.network.protocol.common.custom.CustomPacketPayload;
import net.minecraft.server.level.ServerPlayer;

/** The one message of this mod: the server tells a player's game to open the field guide, and what is in it. */
public final class Network
{
    private static final String VERSION = "2";

    private Network()
    {}

    public static void openGuide(ServerPlayer player, CompoundTag contents)
    {
        PacketDistributor.sendToPlayer(player, new OpenGuide(contents));
    }

    static void onRegisterPayloads(RegisterPayloadHandlersEvent event)
    {
        event.registrar(VERSION).playToClient(OpenGuide.TYPE, OpenGuide.CODEC, (message, context) -> WildlifeClient.openGuide(message.contents));
    }

    private record OpenGuide(CompoundTag contents) implements CustomPacketPayload
    {
        private static final Type<OpenGuide> TYPE = new Type<>(WaterWildlife.id("open_guide"));
        private static final StreamCodec<ByteBuf, OpenGuide> CODEC = ByteBufCodecs.COMPOUND_TAG.map(OpenGuide::new, OpenGuide::contents);

        @Override
        public Type<OpenGuide> type()
        {
            return TYPE;
        }
    }
}

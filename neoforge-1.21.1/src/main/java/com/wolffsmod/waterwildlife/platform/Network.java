package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.aquarium.AquariumNews;
import com.wolffsmod.waterwildlife.client.WildlifeClient;
import io.netty.buffer.ByteBuf;
import net.neoforged.neoforge.network.PacketDistributor;
import net.neoforged.neoforge.network.event.RegisterPayloadHandlersEvent;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.RegistryFriendlyByteBuf;
import net.minecraft.network.chat.ComponentSerialization;
import net.minecraft.network.codec.ByteBufCodecs;
import net.minecraft.network.codec.StreamCodec;
import net.minecraft.network.protocol.common.custom.CustomPacketPayload;
import net.minecraft.server.level.ServerPlayer;

/** What the server tells a player's game: to open the field guide and what is in it, and how the animals of an aquarium fare. */
public final class Network
{
    private static final String VERSION = "3";

    private Network()
    {}

    public static void openGuide(ServerPlayer player, CompoundTag contents)
    {
        PacketDistributor.sendToPlayer(player, new OpenGuide(contents));
    }

    public static void showAquarium(ServerPlayer player, AquariumNews news)
    {
        PacketDistributor.sendToPlayer(player, new ShowAquarium(news));
    }

    static void onRegisterPayloads(RegisterPayloadHandlersEvent event)
    {
        event.registrar(VERSION).playToClient(OpenGuide.TYPE, OpenGuide.CODEC, (message, context) -> WildlifeClient.openGuide(message.contents)).playToClient(ShowAquarium.TYPE, ShowAquarium.CODEC,
            (message, context) -> WildlifeClient.showAquarium(message.news));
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

    private record ShowAquarium(AquariumNews news) implements CustomPacketPayload
    {
        private static final Type<ShowAquarium> TYPE = new Type<>(WaterWildlife.id("show_aquarium"));
        private static final StreamCodec<RegistryFriendlyByteBuf, AquariumNews.Resident> RESIDENT = StreamCodec.composite(ByteBufCodecs.STRING_UTF8, AquariumNews.Resident::item, ByteBufCodecs.VAR_INT,
            AquariumNews.Resident::count, ComponentSerialization.STREAM_CODEC.apply(ByteBufCodecs.list()), AquariumNews.Resident::lines, AquariumNews.Resident::new);
        private static final StreamCodec<RegistryFriendlyByteBuf, ShowAquarium> CODEC = StreamCodec
            .composite(ComponentSerialization.STREAM_CODEC, AquariumNews::water, RESIDENT.apply(ByteBufCodecs.list()), AquariumNews::residents, AquariumNews::new)
            .map(ShowAquarium::new, ShowAquarium::news);

        @Override
        public Type<ShowAquarium> type()
        {
            return TYPE;
        }
    }
}

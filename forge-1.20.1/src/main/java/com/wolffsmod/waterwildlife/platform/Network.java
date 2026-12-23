package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.aquarium.AquariumNews;
import com.wolffsmod.waterwildlife.client.WildlifeClient;
import net.minecraftforge.network.NetworkDirection;
import net.minecraftforge.network.NetworkRegistry;
import net.minecraftforge.network.PacketDistributor;
import net.minecraftforge.network.simple.SimpleChannel;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.FriendlyByteBuf;
import net.minecraft.server.level.ServerPlayer;

import java.util.Objects;

/** What the server tells a player's game: to open the field guide and what is in it, and how the animals of an aquarium fare. */
public final class Network
{
    private static final String VERSION = "3";
    private static final SimpleChannel CHANNEL = NetworkRegistry.newSimpleChannel(WaterWildlife.id("main"), () -> VERSION, VERSION::equals, VERSION::equals);

    private Network()
    {}

    public static void openGuide(ServerPlayer player, CompoundTag contents)
    {
        CHANNEL.send(PacketDistributor.PLAYER.with(() -> player), new OpenGuide(contents));
    }

    public static void showAquarium(ServerPlayer player, AquariumNews news)
    {
        CHANNEL.send(PacketDistributor.PLAYER.with(() -> player), new ShowAquarium(news));
    }

    static void initialize()
    {
        CHANNEL.messageBuilder(OpenGuide.class, 0, NetworkDirection.PLAY_TO_CLIENT).encoder(OpenGuide::write).decoder(OpenGuide::read)
            .consumerMainThread((message, context) -> WildlifeClient.openGuide(message.contents)).add();
        CHANNEL.messageBuilder(ShowAquarium.class, 1, NetworkDirection.PLAY_TO_CLIENT).encoder(ShowAquarium::write).decoder(ShowAquarium::read)
            .consumerMainThread((message, context) -> WildlifeClient.showAquarium(message.news)).add();
    }

    private record OpenGuide(CompoundTag contents)
    {
        private void write(FriendlyByteBuf buffer)
        {
            buffer.writeNbt(this.contents);
        }

        private static OpenGuide read(FriendlyByteBuf buffer)
        {
            return new OpenGuide(Objects.requireNonNull(buffer.readNbt()));
        }
    }

    private record ShowAquarium(AquariumNews news)
    {
        private void write(FriendlyByteBuf buffer)
        {
            buffer.writeComponent(this.news.water());
            buffer.writeCollection(this.news.residents(), (out, resident) ->
            {
                out.writeUtf(resident.item());
                out.writeVarInt(resident.count());
                out.writeCollection(resident.lines(), FriendlyByteBuf::writeComponent);
            });
        }

        private static ShowAquarium read(FriendlyByteBuf buffer)
        {
            return new ShowAquarium(
                new AquariumNews(buffer.readComponent(), buffer.readList(in -> new AquariumNews.Resident(in.readUtf(), in.readVarInt(), in.readList(FriendlyByteBuf::readComponent)))));
        }
    }
}

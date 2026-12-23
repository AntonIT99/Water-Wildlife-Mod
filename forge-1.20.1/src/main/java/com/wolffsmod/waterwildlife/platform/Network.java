package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.client.WildlifeClient;
import net.minecraftforge.network.NetworkDirection;
import net.minecraftforge.network.NetworkRegistry;
import net.minecraftforge.network.PacketDistributor;
import net.minecraftforge.network.simple.SimpleChannel;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.FriendlyByteBuf;
import net.minecraft.server.level.ServerPlayer;

import java.util.Objects;

/** The one message of this mod: the server tells a player's game to open the field guide, and what is in it. */
public final class Network
{
    private static final String VERSION = "2";
    private static final SimpleChannel CHANNEL = NetworkRegistry.newSimpleChannel(WaterWildlife.id("main"), () -> VERSION, VERSION::equals, VERSION::equals);

    private Network()
    {}

    public static void openGuide(ServerPlayer player, CompoundTag contents)
    {
        CHANNEL.send(PacketDistributor.PLAYER.with(() -> player), new OpenGuide(contents));
    }

    static void initialize()
    {
        CHANNEL.messageBuilder(OpenGuide.class, 0, NetworkDirection.PLAY_TO_CLIENT).encoder(OpenGuide::write).decoder(OpenGuide::read)
            .consumerMainThread((message, context) -> WildlifeClient.openGuide(message.contents)).add();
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
}

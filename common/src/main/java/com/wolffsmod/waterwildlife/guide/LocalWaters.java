package com.wolffsmod.waterwildlife.guide;

import com.wolffsmod.waterwildlife.ecology.Realm;
import com.wolffsmod.waterwildlife.ecology.Waters;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
import com.wolffsmod.waterwildlife.world.WildlifeSpawner;
import org.jetbrains.annotations.Nullable;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;

import java.util.EnumMap;
import java.util.Locale;
import java.util.Map;
import java.util.WeakHashMap;

/** Which part of the real world the waters around a player belong to: for the open guide, and for whoever walks with it in hand. */
public final class LocalWaters
{
    private static final int INTERVAL = 20;

    /**
     * What each player who holds the guide was told last, for each of the waters. So neither the way along the edge of a
     * swamp nor every river of the same area brings the message again.
     */
    private static final Map<ServerPlayer, Map<Waters, Realm>> TOLD = new WeakHashMap<>();

    private LocalWaters()
    {}

    /** Nearest first. Empty without water, and where regions do not apply. */
    public static Map<Waters, Realm> around(ServerPlayer player)
    {
        return WildlifeSpawner.of(player.serverLevel()).homeRealms(player.serverLevel(), player.blockPosition());
    }

    public static void tick(ServerLevel level)
    {
        for (ServerPlayer player : level.players())
        {
            if ((level.getGameTime() + player.getId()) % INTERVAL != 0)
                continue;
            Component news = news(player);
            if (news != null)
                player.displayClientMessage(news, true);
        }
    }

    /** What a player with the guide in hand does not know yet about the nearest water, or null. */
    @Nullable
    public static Component news(ServerPlayer player)
    {
        if (!WildlifeConfig.showRegion() || player.isSpectator() || !player.isHolding(WildlifeItems.FIELD_GUIDE.get()))
        {
            TOLD.remove(player);
            return null;
        }
        Map.Entry<Waters, Realm> nearest = around(player).entrySet().stream().findFirst().orElse(null);
        if (nearest == null || TOLD.computeIfAbsent(player, key -> new EnumMap<>(Waters.class)).put(nearest.getKey(), nearest.getValue()) == nearest.getValue())
            return null;
        return text(nearest.getKey(), nearest.getValue());
    }

    public static Component text(Waters waters, Realm realm)
    {
        return Component.translatable("guide.waterwildlife.waters_here", Component.translatable("commands.waterwildlife.region.waters." + name(waters)),
            Component.translatable("guide.waterwildlife.realm." + name(realm)));
    }

    // ---- on the way to the player's game

    static CompoundTag save(Map<Waters, Realm> realms)
    {
        CompoundTag tag = new CompoundTag();
        realms.forEach((waters, realm) -> tag.putString(waters.name(), realm.name()));
        return tag;
    }

    public static Map<Waters, Realm> load(CompoundTag tag)
    {
        Map<Waters, Realm> realms = new EnumMap<>(Waters.class);
        for (Waters waters : Waters.values())
            if (tag.contains(waters.name()))
                realms.put(waters, Realm.valueOf(tag.getString(waters.name())));
        return realms;
    }

    private static String name(Enum<?> value)
    {
        return value.name().toLowerCase(Locale.ROOT);
    }
}
